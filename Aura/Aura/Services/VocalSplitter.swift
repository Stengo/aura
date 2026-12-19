import Accelerate
import AVFoundation
import CoreML
import os

/// One song as the singer hears it: the whole mix, and the lead vocals the model found in it.
///
/// Both sides come from the same decode, so taking one from the other is exact. Subtracting
/// the vocals from what the player decodes instead would need the two decoders to agree to
/// the sample, which they don't across formats and seeks, and a millisecond apart the voice
/// comes back as a comb filter.
final class VocalStems: @unchecked Sendable {
    static let sampleRate = 44_100.0
    /// Samples each pass of the model settles.
    static let segment = VocalSplitter.window - 2 * VocalSplitter.context
    /// Either side of a seam, where one pass fades into the next.
    static let seam = 1024
    /// Both stems sit in memory, 21 MB a minute: a mix tape an hour long would not fit.
    static let longest: TimeInterval = 15 * 60

    let frames: Int
    let segments: Int
    /// Left mix, right mix, left vocals, right vocals, one after the other.
    private let samples: UnsafeMutablePointer<Int16>
    /// 1 once a segment's vocals are in. Written by the splitter, read by the audio thread:
    /// a single byte, and a late read only plays the original a moment longer.
    private let done: UnsafeMutablePointer<UInt8>

    private struct Filling {
        /// Frames of the mix that are in, from the start.
        var reached = 0
        var isComplete = false, hasFailed = false, isStopped = false
        var task: Task<Void, Never>?
    }
    private let filling = OSAllocatedUnfairLock(initialState: Filling())

    /// `interleaved` is the song decoded to 44.1 kHz stereo.
    convenience init(interleaved: [Int16]) {
        self.init(frames: interleaved.count / 2)
        interleaved.withUnsafeBufferPointer { add($0, at: 0) }
        filling.withLock { $0.isComplete = true }
    }

    /// A song of this length, its mix still to come.
    private init(frames: Int) {
        self.frames = frames
        segments = max(1, (frames + Self.segment - 1) / Self.segment)
        samples = .allocate(capacity: max(1, frames * 4))
        samples.initialize(repeating: 0, count: max(1, frames * 4))
        done = .allocate(capacity: segments)
        done.initialize(repeating: 0, count: segments)
    }

    /// A piece of the mix. What is in already stays untouched: it may be playing.
    private func add(_ interleaved: UnsafeBufferPointer<Int16>, at frame: Int) {
        let from = max(frame, filling.withLock { $0.reached }), to = min(frames, frame + interleaved.count / 2)
        guard from < to else { return }
        for i in from..<to {
            samples[i] = interleaved[(i - frame) * 2]
            samples[frames + i] = interleaved[(i - frame) * 2 + 1]
        }
    }

    private func reached(_ frame: Int) { filling.withLock { $0.reached = max($0.reached, min(frame, frames)) } }

    var isComplete: Bool { filling.withLock { $0.isComplete } }
    var hasFailed: Bool { filling.withLock { $0.hasFailed } }
    var isStopped: Bool { filling.withLock { $0.isStopped } }

    /// Gives up on the rest of a song nobody waits for any more.
    func stop() {
        filling.withLock {
            guard !$0.isComplete else { return }
            $0.isStopped = true
            $0.task?.cancel()
        }
    }

    /// Whether the mix is in as far as the model listens for this segment.
    func canSplit(_ segment: Int) -> Bool {
        filling.withLock { $0.isComplete || (segment + 1) * Self.segment + VocalSplitter.context + VocalSplitter.fft <= $0.reached }
    }

    deinit {
        samples.deallocate()
        done.deallocate()
    }

    func mix(_ channel: Int) -> UnsafeMutablePointer<Int16> { samples + channel * frames }
    func vocals(_ channel: Int) -> UnsafeMutablePointer<Int16> { samples + (2 + channel) * frames }

    func isDone(_ segment: Int) -> Bool { done[segment] != 0 }
    func markDone(_ segment: Int) { done[segment] = 1 }

    /// The segment a moment falls in, clamped to the song.
    func segment(at frame: Int) -> Int { min(segments - 1, max(0, frame / Self.segment)) }

    /// Whether the vocals are known all the way from one frame to another.
    func isReady(from first: Int, to last: Int) -> Bool {
        (segment(at: first)...max(segment(at: first), segment(at: last))).allSatisfy(isDone)
    }

    /// What to split next: from the moment playing to the end, then what came before it.
    func nextSegment(from frame: Int) -> Int? {
        let here = segment(at: frame)
        return ((here..<segments).first { !isDone($0) } ?? (0..<here).first { !isDone($0) }).flatMap { canSplit($0) ? $0 : nil }
    }

    /// Whether a segment isn't needed soon: a quarter of a minute off, or already played, where only a
    /// seek back wants it. The one playing never waits, though it began before the playhead.
    static func canWait(_ index: Int, playing frame: Int) -> Bool {
        let begins = index * segment
        return begins > frame + Int(15 * sampleRate) || begins + segment <= frame
    }

    /// What to work on, of the song playing and the one after it: enough of this one to be safe,
    /// then the start of the next, so that a skip finds it ready, and only then the rest of both.
    /// What has already played comes last, as only a seek back needs it.
    static func choose(playing: VocalStems, at frame: Int, next: VocalStems?) -> (stems: VocalStems, segment: Int, soon: Bool)? {
        let ahead = playing.nextSegment(from: frame).flatMap { $0 >= playing.segment(at: frame) ? $0 : nil }
        if let ahead, !canWait(ahead, playing: frame) { return (playing, ahead, true) }
        let opening = next?.nextSegment(from: 0)
        if let next, let opening, !canWait(opening, playing: 0) { return (next, opening, true) }
        if let ahead { return (playing, ahead, false) }
        if let next, let opening { return (next, opening, false) }
        return playing.nextSegment(from: frame).map { (playing, $0, false) }
    }

    // MARK: Decoding

    /// The song from its file, handed back at once and decoded behind it, so that the splitting
    /// starts with the first seconds. `opening` is the file's beginning where the rest has yet to
    /// arrive: it decodes to the very samples the whole file does.
    static func open(_ opening: URL?, then file: @escaping @Sendable () async throws -> URL) async throws -> VocalStems {
        let first: URL
        if let opening { first = opening } else { first = try await file() }
        let length = try await AVURLAsset(url: first, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
            .load(.duration).seconds
        guard !(length > longest) else { throw VocalError.tooLong }
        // A stream that names no length is decoded to its end to learn it.
        guard length.isFinite, length > 0 else {
            var pcm: [Int16] = []
            try await decode(first) { pcm.append(contentsOf: $0) }
            return VocalStems(interleaved: pcm)
        }
        let stems = VocalStems(frames: Int((length * sampleRate).rounded()))
        let task = Task.detached(priority: .userInitiated) {
            do {
                if opening != nil {
                    defer { removeCopy(first) }
                    var at = 0
                    // The last moment of a cut file is left to the whole one.
                    try await decode(first) { stems.add($0, at: at); at += $0.count / 2; stems.reached(at - 8192) }
                }
                let whole = opening == nil ? first : try await file()
                defer { removeCopy(whole) }
                var at = 0
                try await decode(whole) { stems.add($0, at: at); at += $0.count / 2; stems.reached(at - 8192) }
                stems.filling.withLock { $0.isComplete = true }
            } catch {
                // Skipped past is no failure.
                if !(error is CancellationError), !stems.isStopped { AppLogger.shared.log("⚠️ Song not decoded for its vocals: \(error)") }
                stems.filling.withLock { $0.hasFailed = true }
            }
        }
        stems.filling.withLock { $0.task = task }
        return stems
    }

    /// The links made for decoding go; a download is the user's.
    private static func removeCopy(_ url: URL) {
        guard url.path.hasPrefix(FileManager.default.temporaryDirectory.path) else { return }
        try? FileManager.default.removeItem(at: url)
    }

    /// Interleaved 44.1 kHz stereo, piece after piece, each at the time the player plays it.
    static func decode(_ url: URL, to take: (UnsafeBufferPointer<Int16>) -> Void) async throws {
        let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else { throw VocalError.unreadable }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false
        ])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? VocalError.unreadable }
        var total = 0
        var piece: [Int16] = []
        while let buffer = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let block = CMSampleBufferGetDataBuffer(buffer) else { continue }
            let count = CMBlockBufferGetDataLength(block) / 2
            // The first piece says where the song starts; the rest follow on.
            let at = CMSampleBufferGetPresentationTimeStamp(buffer).seconds
            if total == 0, at.isFinite, at > 0, at < 5 {
                let silence = [Int16](repeating: 0, count: Int((at * sampleRate).rounded()) * 2)
                silence.withUnsafeBufferPointer(take)
            }
            if piece.count < count { piece = [Int16](repeating: 0, count: count) }
            let status = piece.withUnsafeMutableBytes {
                CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: count * 2, destination: $0.baseAddress!)
            }
            guard status == noErr else { throw VocalError.unreadable }
            piece.withUnsafeBufferPointer { take(UnsafeBufferPointer(rebasing: $0[..<count])) }
            total += count
            // A stream that names no length is caught here instead.
            guard Double(total) < (longest + 5) * sampleRate * 2 else { throw VocalError.tooLong }
        }
        guard reader.status == .completed, total > 0 else { throw reader.error ?? VocalError.unreadable }
    }
}

enum VocalError: Error { case unreadable, tooLong, modelMissing, tooSlow }

/// Finds the lead vocals in a piece of a song, on the Neural Engine.
///
/// The model is anvuew's karaoke BS-RoFormer: it takes out the lead and leaves the backing
/// vocals in the band. It answers with a mask, the share of each point of the spectrum that is
/// the voice. `scripts/vocal-model/convert.py` makes the Core ML file from the published one,
/// laid out so that an Apple TV 4K (2022) runs it two and a half times faster than the song plays.
///
/// It hears 4.5 seconds at a time. At 3 it was quicker still but mistook one singer of a duet
/// for the other. At 6 it was better on some of five songs tried and worse on that duet, and
/// slower to catch up after a seek.
final class VocalSplitter: @unchecked Sendable {
    static let parts = 4
    static let fft = 2048
    static let hop = 512
    static let columns = 384
    static let bins = fft / 2 + 1
    static let window = hop * (columns - 1)
    /// Heard by the model on both sides of a segment but not kept: it guesses worst at its edges.
    static let context = 32 * hop

    private let predict: (MLMultiArray) throws -> MLMultiArray
    private let forward: vDSP_DFT_Setup
    private let inverse: vDSP_DFT_Setup
    private let hann: [Float]
    private let input: MLMultiArray

    /// The model pinned to the Neural Engine: left to choose, Core ML may pick the GPU, whose
    /// compiler aborted the whole app on tvOS 27.2, and the GPU is busy drawing Now Playing.
    ///
    /// It comes in four parts, run one after the other: whole, or in fewer, its first compile
    /// takes longer and more often ends on the CPU.
    /// `partLoaded` is called after each, for a device that has to compile them first.
    convenience init(partLoaded: () -> Void = {}) throws {
        let parts = try (1...Self.parts).map { number in
            guard let url = Bundle.main.url(forResource: "VocalSplit\(number)", withExtension: "mlmodelc") else {
                throw VocalError.modelMissing
            }
            let part = try Self.loadPart(url)
            partLoaded()
            return part
        }
        try self.init { spectrum in
            try parts.reduce(spectrum) { array, part in
                guard let input = part.modelDescription.inputDescriptionsByName.keys.first,
                      let output = part.modelDescription.outputDescriptionsByName.keys.first,
                      let result = try part.prediction(from: MLDictionaryFeatureProvider(dictionary: [input: array]))
                        .featureValue(for: output)?.multiArrayValue
                else { throw VocalError.modelMissing }
                return result
            }
        }
    }

    /// One part, on the Neural Engine or not at all.
    ///
    /// Its first compile on a device now and then falls back to the CPU without a word. There a
    /// part takes over a gigabyte, enough for tvOS to end the app, and runs ten times too slowly.
    /// On the Neural Engine it takes a few megabytes, so the memory tells; a second try takes.
    private static func loadPart(_ url: URL) throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        for _ in 1...3 {
            // Compiling keeps every core busy: let a device at its limit cool down first.
            for _ in 0..<30 where ProcessInfo.processInfo.thermalState == .critical { Thread.sleep(forTimeInterval: 1) }
            let before = memoryInUse
            let part: MLModel? = try autoreleasepool {
                let part = try MLModel(contentsOf: url, configuration: configuration)
                let taken = memoryInUse - before
                return taken < 200 << 20 ? part : nil
            }
            if let part { return part }
        }
        throw VocalError.tooSlow
    }

    private static var memoryInUse: Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return status == KERN_SUCCESS ? Int(info.phys_footprint) : 0
    }

    /// `predict` gives the voice's mask for a mix's spectrum; the tests pass their own.
    init(predict: @escaping (MLMultiArray) throws -> MLMultiArray) throws {
        guard let forward = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(Self.fft), .FORWARD),
              let inverse = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(Self.fft), .INVERSE)
        else { throw VocalError.modelMissing }
        self.predict = predict
        self.forward = forward
        self.inverse = inverse
        hann = (0..<Self.fft).map { 0.5 - 0.5 * cos(2 * .pi * Float($0) / Float(Self.fft)) }
        input = try MLMultiArray(shape: [1, 4, Self.bins as NSNumber, Self.columns as NSNumber], dataType: .float16)
    }

    deinit {
        vDSP_DFT_DestroySetup(forward)
        vDSP_DFT_DestroySetup(inverse)
    }

    /// Writes one segment's vocals into `stems`.
    func split(_ segment: Int, of stems: VocalStems) throws {
        let size = Self.bins * Self.columns
        let origin = segment * VocalStems.segment - Self.context

        // Planes of columns × bins: left real, left imaginary, right real, right imaginary.
        var mix = [Float](repeating: 0, count: size * 4)
        for channel in 0..<2 { analyse(stems, channel: channel, from: origin, into: &mix, plane: channel * 2) }
        try fill(input, from: mix)
        let mask = try read(predict(input))

        // vocals = mix × mask, as complex numbers.
        var vocals = [Float](repeating: 0, count: size * 4)
        for real in [0, 2 * size] {
            let imaginary = real + size
            for i in 0..<size {
                let a = mix[real + i], b = mix[imaginary + i], c = mask[real + i], d = mask[imaginary + i]
                vocals[real + i] = a * c - b * d
                vocals[imaginary + i] = a * d + b * c
            }
        }
        for channel in 0..<2 { synthesise(vocals, plane: channel * 2, into: stems, channel: channel, segment: segment) }
        stems.markDone(segment)
    }

    // MARK: Spectrum

    private func analyse(_ stems: VocalStems, channel: Int, from origin: Int, into planes: inout [Float], plane: Int) {
        let n = Self.fft, half = n / 2, size = Self.bins * Self.columns
        let source = stems.mix(channel)
        var frame = [Float](repeating: 0, count: n)
        var even = [Float](repeating: 0, count: half), odd = even, real = even, imaginary = even
        for column in 0..<Self.columns {
            let start = origin + column * Self.hop - half
            let first = max(0, -start), last = min(n, stems.frames - start)
            vDSP_vclr(&frame, 1, vDSP_Length(n))
            guard first < last else { continue }
            for i in first..<last { frame[i] = Float(source[start + i]) / 32_768 * hann[i] }
            for i in 0..<half { even[i] = frame[2 * i]; odd[i] = frame[2 * i + 1] }
            vDSP_DFT_Execute(forward, even, odd, &real, &imaginary)
            let at = column * Self.bins
            // The real-input transform comes out doubled.
            for bin in 1..<half {
                planes[plane * size + at + bin] = real[bin] * 0.5
                planes[(plane + 1) * size + at + bin] = imaginary[bin] * 0.5
            }
            // The first and last bins are real numbers, packed into one pair.
            planes[plane * size + at] = real[0] * 0.5
            planes[plane * size + at + half] = imaginary[0] * 0.5
        }
    }

    private func synthesise(_ planes: [Float], plane: Int, into stems: VocalStems, channel: Int, segment: Int) {
        let n = Self.fft, half = n / 2, size = Self.bins * Self.columns
        var output = [Float](repeating: 0, count: Self.window + n)
        var real = [Float](repeating: 0, count: half), imaginary = real, even = real, odd = real
        for column in 0..<Self.columns {
            let at = column * Self.bins
            for bin in 1..<half {
                real[bin] = planes[plane * size + at + bin]
                imaginary[bin] = planes[(plane + 1) * size + at + bin]
            }
            real[0] = planes[plane * size + at]
            imaginary[0] = planes[plane * size + at + half]
            vDSP_DFT_Execute(inverse, real, imaginary, &even, &odd)
            let start = column * Self.hop
            for i in 0..<half {
                output[start + 2 * i] += even[i] * hann[2 * i]
                output[start + 2 * i + 1] += odd[i] * hann[2 * i + 1]
            }
        }
        // The squared windows at this overlap add up to a constant: 3/8 · length / hop.
        let scale = 32_768 / (Float(n) * 0.375 * Float(n) / Float(Self.hop))
        let seam = VocalStems.seam
        let target = stems.vocals(channel), begin = segment * VocalStems.segment
        let leading = segment > 0, trailing = segment < stems.segments - 1
        for i in (leading ? -seam : 0)..<(VocalStems.segment + (trailing ? seam : 0)) {
            let frame = begin + i
            guard frame < stems.frames else { break }
            var value = output[half + Self.context + i] * scale
            // Both passes cover a seam, one falling as the other rises: their sum is whole.
            if leading, i < seam { value *= (Float(i + seam) + 0.5) / Float(2 * seam) }
            if trailing, i >= VocalStems.segment - seam {
                value *= (Float(VocalStems.segment + seam - i) - 0.5) / Float(2 * seam)
            }
            target[frame] = Int16(max(-32_768, min(32_767, Float(target[frame]) + value.rounded())))
        }
    }

    // MARK: Model arrays

    /// The model holds bins × columns in half precision, the transforms columns × bins in full.
    private func fill(_ array: MLMultiArray, from planes: [Float]) throws {
        let size = Self.bins * Self.columns
        let channelStride = array.strides[1].intValue, rowStride = array.strides[2].intValue
        var turned = [Float](repeating: 0, count: size)
        try array.withUnsafeMutableBytes { raw, _ in
            for plane in 0..<4 {
                planes.withUnsafeBufferPointer {
                    vDSP_mtrans($0.baseAddress! + plane * size, 1, &turned, 1,
                                vDSP_Length(Self.bins), vDSP_Length(Self.columns))
                }
                try turned.withUnsafeMutableBytes { floats in
                    var from = vImage_Buffer(data: floats.baseAddress!, height: vImagePixelCount(Self.bins),
                                             width: vImagePixelCount(Self.columns), rowBytes: Self.columns * 4)
                    var to = vImage_Buffer(data: raw.baseAddress! + plane * channelStride * 2,
                                           height: vImagePixelCount(Self.bins),
                                           width: vImagePixelCount(Self.columns), rowBytes: rowStride * 2)
                    guard vImageConvert_PlanarFtoPlanar16F(&from, &to, 0) == kvImageNoError
                    else { throw VocalError.unreadable }
                }
            }
        }
    }

    private func read(_ array: MLMultiArray) throws -> [Float] {
        let size = Self.bins * Self.columns
        let channelStride = array.strides[1].intValue, rowStride = array.strides[2].intValue
        var planes = [Float](repeating: 0, count: size * 4)
        var turned = [Float](repeating: 0, count: size)
        try array.withUnsafeBytes { raw in
            for plane in 0..<4 {
                try turned.withUnsafeMutableBytes { floats in
                    let source = UnsafeMutableRawPointer(mutating: raw.baseAddress! + plane * channelStride * 2)
                    var from = vImage_Buffer(data: source, height: vImagePixelCount(Self.bins),
                                             width: vImagePixelCount(Self.columns), rowBytes: rowStride * 2)
                    var to = vImage_Buffer(data: floats.baseAddress!, height: vImagePixelCount(Self.bins),
                                           width: vImagePixelCount(Self.columns), rowBytes: Self.columns * 4)
                    guard vImageConvert_Planar16FtoPlanarF(&from, &to, 0) == kvImageNoError
                    else { throw VocalError.unreadable }
                }
                planes.withUnsafeMutableBufferPointer {
                    vDSP_mtrans(turned, 1, $0.baseAddress! + plane * size, 1,
                                vDSP_Length(Self.columns), vDSP_Length(Self.bins))
                }
            }
        }
        return planes
    }
}
