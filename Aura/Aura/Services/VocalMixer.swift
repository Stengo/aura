import AVFoundation
import os

/// Plays one item's band and voice at the level asked for. Apart from `give` and `playhead`
/// it belongs to the audio thread of its tap, and never waits there.
final class VocalMixer: @unchecked Sendable {
    private static let lead = 2.5

    let songId: String
    private let level: UnsafeMutablePointer<Float>
    private let incoming = OSAllocatedUnfairLock<VocalStems?>(initialState: nil)
    private let position: UnsafeMutablePointer<Int>
    private let heard: UnsafeMutablePointer<Bool>
    private var stems: VocalStems?
    /// Only touched under the lock of `incoming`.
    private var retired: [VocalStems] = []
    private var offset: TimeInterval
    private var started = false
    private var rate = VocalStems.sampleRate
    /// Where the next buffer should begin, to tell a seek from a rounded clock.
    private var expected = -1.0
    /// How much of the split is heard (the rest is the original), and the voice's level in it.
    private var wet: Float = 0
    private var voice: Float = 1

    init(songId: String, offset: TimeInterval, level: UnsafeMutablePointer<Float>) {
        self.songId = songId
        self.offset = offset
        self.level = level
        position = .allocate(capacity: 1)
        position.initialize(to: -1)
        heard = .allocate(capacity: 1)
        heard.initialize(to: false)
    }

    deinit {
        position.deallocate()
        heard.deallocate()
    }

    func give(_ new: VocalStems) {
        incoming.withLock {
            if let old = $0 {
                guard old !== new, old.isStopped else { return }
                // Kept, so that the audio thread is never the one to free it.
                retired.append(old)
            }
            $0 = new
        }
    }

    /// The song's stems once it has them. It keeps to the first, unless they were given up on.
    var given: VocalStems? { incoming.withLock { $0 } }

    /// The frame last played, nil before the first.
    var playhead: Int? { position.pointee < 0 ? nil : position.pointee }

    /// Whether the last buffer played the split song rather than the original.
    var isHeard: Bool { heard.pointee }

    func prepare(sampleRate: Double) {
        rate = sampleRate
        expected = -1
        wet = 0
        heard.pointee = false
    }

    func process(_ bufferList: UnsafeMutablePointer<AudioBufferList>, frames: Int, start: CMTime) {
        guard start.isNumeric, frames > 0 else { return }
        // A stream reopened partway usually counts from zero; one that kept the song's own
        // clock needs no offset. The same reading `AudioPlayer` makes of it.
        if !started {
            started = true
            if offset > 0, start.seconds > 2 { offset -= start.seconds }
        }
        let step = VocalStems.sampleRate / rate
        var at = (offset + start.seconds) * VocalStems.sampleRate
        if abs(at - expected) < 64 { at = expected }
        expected = at + Double(frames) * step
        position.pointee = max(0, Int(at))

        if let given = incoming.withLockIfAvailable({ $0 }) ?? nil, given !== stems { stems = given }
        let target = level.pointee
        guard let stems else { voice = target; return }
        defer { heard.pointee = wet > 0 }
        let first = Int(at), last = Int(expected) + 2
        // Taken out only with a few seconds in hand, so the voice doesn't come and go while
        // the split is catching up with the song.
        let margin = wet > 0 ? 0 : Int(Self.lead * VocalStems.sampleRate)
        let plays = target < 1 && first >= 1 && last < stems.frames && stems.isReady(from: first, to: last + margin)
        let wetEnd: Float = plays ? 1 : 0
        guard wet > 0 || wetEnd > 0 else { voice = target; return }
        // Fading back to the original holds the voice where it was: the fade brings it up.
        let voiceEnd = target < 1 ? target : voice
        defer { wet = wetEnd; voice = voiceEnd }
        guard first >= 1, last < stems.frames else { return }

        let buffers = UnsafeMutableAudioBufferListPointer(bufferList)
        let channels = buffers.reduce(0) { $0 + Int($1.mNumberChannels) }
        guard channels == 1 || channels == 2 else { return }
        for channel in 0..<channels {
            let split = buffers.count > 1
            guard let data = buffers[split ? channel : 0].mData?.assumingMemoryBound(to: Float.self) else { continue }
            let stride = split ? 1 : channels
            let out = data + (split ? 0 : channel)
            mix(stems, channel: channel, mono: channels == 1, into: out, stride: stride, frames: frames,
                from: at, step: step, wetEnd: wetEnd, voiceEnd: voiceEnd)
        }
    }

    private func mix(_ stems: VocalStems, channel: Int, mono: Bool, into out: UnsafeMutablePointer<Float>, stride: Int,
                     frames: Int, from: Double, step: Double, wetEnd: Float, voiceEnd: Float) {
        let song = stems.mix(channel), lead = stems.vocals(channel)
        let song2 = stems.mix(1), lead2 = stems.vocals(1)
        let wetStep = (wetEnd - wet) / Float(frames), voiceStep = (voiceEnd - voice) / Float(frames)
        var wetNow = wet, voiceNow = voice
        let whole = step == 1
        for n in 0..<frames {
            let p = from + Double(n) * step
            let i = Int(p)
            // Sample for sample at 44.1 kHz; half a sample off is never heard.
            let t = whole ? 0 : Float(p - Double(i))
            var value = Self.sample(song, i, t) - (1 - voiceNow) * Self.sample(lead, i, t)
            if mono { value = (value + Self.sample(song2, i, t) - (1 - voiceNow) * Self.sample(lead2, i, t)) / 2 }
            out[n * stride] += (value / 32_768 - out[n * stride]) * wetNow
            wetNow += wetStep
            voiceNow += voiceStep
        }
    }

    /// Between samples, the cubic through the four around it.
    // ponytail: dulls the top octave of 48 kHz+ files slightly; resample the stems if it shows.
    @inline(__always)
    private static func sample(_ x: UnsafeMutablePointer<Int16>, _ i: Int, _ t: Float) -> Float {
        guard t != 0 else { return Float(x[i]) }
        let a = Float(x[i - 1]), b = Float(x[i]), c = Float(x[i + 1]), d = Float(x[i + 2])
        return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
    }
}
