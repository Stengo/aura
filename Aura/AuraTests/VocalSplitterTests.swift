import Testing
import AVFoundation
import CoreML
import os
@testable import Aura

/// Karaoke's signal path around the model: what is split must add up to the song again, and
/// the player must hear the original wherever the split isn't ready.
@Suite("Vocal splitter")
struct VocalSplitterTests {

    /// A few segments of two tones, a different one on each side.
    private func song(seconds: Double = 10) -> [Int16] {
        (0..<Int(seconds * VocalStems.sampleRate)).flatMap { n -> [Int16] in
            let t = Double(n) / VocalStems.sampleRate
            return [Int16(9000 * sin(2 * .pi * 440 * t)), Int16(7000 * sin(2 * .pi * 1234 * t))]
        }
    }

    /// A model that calls the same share of everything the voice.
    private func splitter(share: Float) throws -> VocalSplitter {
        try VocalSplitter { spectrum in
            let half = try MLMultiArray(shape: spectrum.shape, dataType: .float16)
            memset(half.dataPointer, 0, half.count * 2)
            for plane in [0, 2] {
                for i in 0..<(VocalSplitter.bins * VocalSplitter.columns) {
                    half.dataPointer.assumingMemoryBound(to: UInt16.self)[plane * half.strides[1].intValue + i] = Self.half(share)
                }
            }
            return half
        }
    }

    /// Half precision for the few values the tests use.
    private static func half(_ value: Float) -> UInt16 {
        switch value { case 1: 0x3C00; case 0.5: 0x3800; default: 0 }
    }

    @Test("What the model calls voice comes back sample for sample, seams included", arguments: [Float(1), 0.5, 0])
    func reconstruction(share: Float) throws {
        let stems = VocalStems(interleaved: song())
        let splitter = try splitter(share: share)
        while let segment = stems.nextSegment(from: 0) { try splitter.split(segment, of: stems) }
        #expect(stems.segments > 2)
        for channel in 0..<2 {
            let worst = (0..<stems.frames).map {
                abs(Float(stems.vocals(channel)[$0]) - share * Float(stems.mix(channel)[$0]))
            }.max()!
            #expect(worst <= 4)
        }
    }

    @Test("Splitting starts where the song plays, then goes back for the rest")
    func order() {
        let stems = VocalStems(interleaved: song(seconds: 14))
        let here = 2 * VocalStems.segment + 5
        var visited: [Int] = []
        while let next = stems.nextSegment(from: here) { visited.append(next); stems.markDone(next) }
        #expect(visited == [2, 3, 0, 1])
    }

    @Test("The next song's opening is ready before the rest of this one, so a skip keeps the voice out")
    func nextSong() {
        let seconds = Double(VocalStems.segment) / VocalStems.sampleRate
        let playing = VocalStems(interleaved: song(seconds: 60)), next = VocalStems(interleaved: song(seconds: 60))
        var order: [(Bool, Int)] = []
        while let (stems, segment, _) = VocalStems.choose(playing: playing, at: 3 * VocalStems.segment, next: next) {
            order.append((stems === next, segment))
            stems.markDone(segment)
        }
        #expect(order.count == playing.segments + next.segments)
        let lead = Int(15 / seconds) + 1
        // A quarter minute of this song, the same of the next, the rest, and the past last.
        #expect(order.prefix(lead).allSatisfy { !$0.0 } && order[0].1 == 3)
        #expect(order.dropFirst(lead).prefix(lead).allSatisfy(\.0) && order[lead].1 == 0)
        #expect(order.suffix(3).allSatisfy { !$0.0 && $0.1 < 3 })
    }

    @Test("The opening of a FLAC is split from before the rest arrives, and holds the same sound", arguments: [44_100.0, 48_000])
    func opening(rate: Double) async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let whole = folder.appendingPathComponent("whole.flac"), cut = folder.appendingPathComponent("cut.flac")
        try writeFLAC(to: whole, rate: rate, seconds: 40)
        let data = try Data(contentsOf: whole)
        try data.prefix(data.count / 3).write(to: cut)
        var expected: [Int16] = []
        try await VocalStems.decode(whole) { expected.append(contentsOf: $0) }

        let arrived = OSAllocatedUnfairLock(initialState: false)
        let stems = try await VocalStems.open(cut) {
            while !arrived.withLock({ $0 }) { try await Task.sleep(for: .milliseconds(10)) }
            return whole
        }
        for _ in 0..<300 where !stems.canSplit(0) { try await Task.sleep(for: .milliseconds(10)) }
        #expect(stems.canSplit(0) && !stems.canSplit(stems.segments - 1) && !stems.isComplete)
        arrived.withLock { $0 = true }
        for _ in 0..<300 where !stems.isComplete { try await Task.sleep(for: .milliseconds(10)) }
        #expect(stems.isComplete && abs(stems.frames - expected.count / 2) < 64)
        let count = min(stems.frames, expected.count / 2)
        #expect((0..<count).allSatisfy { stems.mix(0)[$0] == expected[$0 * 2] && stems.mix(1)[$0] == expected[$0 * 2 + 1] })
    }

    private func writeFLAC(to url: URL, rate: Double, seconds: Int) throws {
        let file = try AVAudioFile(forWriting: url, settings: [
            AVFormatIDKey: kAudioFormatFLAC, AVSampleRateKey: rate, AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16
        ])
        let frames = AVAudioFrameCount(rate) * AVAudioFrameCount(seconds)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames))
        buffer.frameLength = frames
        var noise = SystemRandomNumberGenerator()
        for channel in 0..<2 { for i in 0..<Int(frames) { buffer.floatChannelData![channel][i] = Float.random(in: -0.5...0.5, using: &noise) } }
        try file.write(from: buffer)
    }

    @Test("A hot device rests only over what isn't about to play")
    func resting() {
        let middle = 5 * VocalStems.segment + VocalStems.segment / 2
        #expect(!VocalStems.canWait(5, playing: middle))
        #expect(!VocalStems.canWait(6, playing: middle))
        #expect(VocalStems.canWait(4, playing: middle))
        #expect(VocalStems.canWait(20, playing: middle))
    }

    /// Runs a mixer over a buffer holding `original`, and gives back what it left there.
    private func play(_ mixer: VocalMixer, at seconds: Double, frames: Int = 4096, rate: Double = 44_100) -> [Float] {
        var left = [Float](repeating: 0.5, count: frames), right = left
        return left.withUnsafeMutableBytes { l in
            right.withUnsafeMutableBytes { r in
                let list = AudioBufferList.allocate(maximumBuffers: 2)
                defer { free(list.unsafeMutablePointer) }
                list[0] = AudioBuffer(mNumberChannels: 1, mDataByteSize: UInt32(frames * 4), mData: l.baseAddress)
                list[1] = AudioBuffer(mNumberChannels: 1, mDataByteSize: UInt32(frames * 4), mData: r.baseAddress)
                mixer.process(list.unsafeMutablePointer, frames: frames,
                              start: CMTime(seconds: seconds, preferredTimescale: CMTimeScale(rate)))
                return Array(l.bindMemory(to: Float.self))
            }
        }
    }

    /// A song that is nothing but voice, so karaoke plays silence.
    private func allVoice(done: Bool) -> VocalStems {
        let stems = VocalStems(interleaved: [Int16](repeating: 8192, count: 44_100 * 2 * 10))
        for channel in 0..<2 { for i in 0..<stems.frames { stems.vocals(channel)[i] = 8192 } }
        if done { (0..<stems.segments).forEach(stems.markDone) }
        return stems
    }

    @Test("The original plays untouched at full level and while nothing is split yet")
    func untouched() {
        var level: Float = 1
        withUnsafeMutablePointer(to: &level) { level in
            let ready = VocalMixer(songId: "a", offset: 0, level: level)
            ready.give(allVoice(done: true))
            #expect(play(ready, at: 1).allSatisfy { $0 == 0.5 })
            level.pointee = 0
            let waiting = VocalMixer(songId: "a", offset: 0, level: level)
            waiting.give(allVoice(done: false))
            #expect(play(waiting, at: 1).allSatisfy { $0 == 0.5 })
        }
    }

    @Test("The voice goes to the level asked for, without a jump, at any sample rate", arguments: [44_100.0, 48_000, 96_000])
    func levels(rate: Double) {
        var level: Float = 0
        withUnsafeMutablePointer(to: &level) { level in
            let mixer = VocalMixer(songId: "a", offset: 0, level: level)
            mixer.prepare(sampleRate: rate)
            mixer.give(allVoice(done: true))
            let fade = play(mixer, at: 1, rate: rate)
            #expect(fade[0] == 0.5)
            #expect(zip(fade, fade.dropFirst()).allSatisfy { abs($0 - $1) < 0.001 })
            #expect(play(mixer, at: 1 + 4096 / rate, rate: rate).allSatisfy { abs($0) < 0.001 })
            level.pointee = 0.4
            _ = play(mixer, at: 1 + 2 * 4096 / rate, rate: rate)
            #expect(play(mixer, at: 1 + 3 * 4096 / rate, rate: rate).allSatisfy { abs($0 - 0.1) < 0.001 })
        }
    }

    @Test("The voice goes only once the split is a few seconds ahead, and then stays gone")
    func margin() {
        var level: Float = 0
        withUnsafeMutablePointer(to: &level) { level in
            let stems = allVoice(done: false)
            let mixer = VocalMixer(songId: "a", offset: 0, level: level)
            mixer.give(stems)
            stems.markDone(0)
            _ = play(mixer, at: 2)
            #expect(!mixer.isHeard)
            stems.markDone(1)
            _ = play(mixer, at: 2 + 4096 / 44_100)
            #expect(mixer.isHeard)
            // Near the end of what is ready, with nothing after it yet.
            _ = play(mixer, at: 7)
            #expect(mixer.isHeard)
        }
    }

    @Test("Set-up progress only moves forward, whatever pace the device keeps", arguments: [0.1, 0.6, 1, 2.5])
    func setUp(pace: Double) {
        let start = Date(timeIntervalSince1970: 0)
        let progress = SetUpProgress(at: start)
        var now = 0.0, last = 0.0
        for length in [14.0, 13, 13, 20] {
            for step in 1...50 {
                let fraction = progress.fraction(at: start + now + length * pace * Double(step) / 50)
                #expect(fraction >= last && fraction < 1)
                last = fraction
            }
            now += length * pace
            progress.partLoaded(at: start + now)
        }
        #expect(progress.fraction(at: start + now) == 1)
    }

    @Test("A stream reopened partway plays its own part of the song")
    func offset() {
        var level: Float = 0
        withUnsafeMutablePointer(to: &level) { level in
            let mixer = VocalMixer(songId: "a", offset: 5, level: level)
            _ = play(mixer, at: 0.5)
            #expect(mixer.playhead == Int(5.5 * 44_100))
            let kept = VocalMixer(songId: "a", offset: 5, level: level)
            _ = play(kept, at: 5)
            #expect(kept.playhead == 5 * 44_100)
        }
    }
}
