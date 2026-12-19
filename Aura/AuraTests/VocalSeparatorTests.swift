import Testing
import Foundation
import AVFoundation
import CoreML
import os
@testable import Aura

/// The worker behind karaoke: whatever is done with the controls, a song is fetched once, each
/// piece of it is split once, and the player hears that one split.
///
/// Turning the vocals off and on used to start all over on a second copy of the song, while the
/// player went on waiting for the first: "Preparing this song…" for good, on a device kept busy.
@Suite("Vocal separator", .serialized)
struct VocalSeparatorTests {

    private struct Counts { var fetched: [String] = []; var splits = 0; var cancelled: [String] = [] }

    /// A separator with ten-second songs, a model that hears no voice, and a tally of the work.
    private func makeSeparator(fetchTakes: Duration = .zero) -> (VocalSeparator, OSAllocatedUnfairLock<Counts>) {
        let counts = OSAllocatedUnfairLock(initialState: Counts())
        let separator = VocalSeparator(fetch: { song in
            counts.withLock { $0.fetched.append(song.id) }
            do { try await Task.sleep(for: fetchTakes) } catch {
                counts.withLock { $0.cancelled.append(song.id) }
                throw error
            }
            return VocalStems(interleaved: [Int16](repeating: 1000, count: 44_100 * 2 * 10))
        }, makeSplitter: { _ in
            try VocalSplitter { spectrum in
                counts.withLock { $0.splits += 1 }
                let mask = try MLMultiArray(shape: spectrum.shape, dataType: .float16)
                memset(mask.dataPointer, 0, mask.count * 2)
                return mask
            }
        })
        return (separator, counts)
    }

    private func song(_ id: String) throws -> Song {
        try JSONDecoder().decode(Song.self, from: Data(#"{"id":"\#(id)","title":"\#(id)"}"#.utf8))
    }

    /// Waits for the work to come to rest at `splits`, then makes sure it stays there.
    private func settles(_ counts: OSAllocatedUnfairLock<Counts>, at splits: Int) async throws -> Bool {
        for _ in 0..<600 where counts.withLock({ $0.splits }) < splits { try await Task.sleep(for: .milliseconds(50)) }
        try await Task.sleep(for: .milliseconds(700))
        return counts.withLock { $0.splits } == splits
    }

    private let segments = VocalStems(interleaved: [Int16](repeating: 0, count: 44_100 * 2 * 10)).segments

    @Test("Turning the vocals off and on over and over costs nothing extra")
    @MainActor func toggling() async throws {
        let (separator, counts) = makeSeparator()
        let a = try song("a"), mixer = separator.mixer(for: "a", offset: 0)
        for _ in 0..<12 {
            separator.follow(a, level: 0, at: 0)
            try await Task.sleep(for: .milliseconds(40))
            separator.follow(a, level: 1, at: 0)
            #expect(separator.status == .off)
        }
        separator.follow(a, level: 0, at: 0)
        #expect(try await settles(counts, at: segments))
        #expect(counts.withLock { $0.fetched } == ["a"])
        let stems = try #require(mixer.given)
        #expect((0..<stems.segments).allSatisfy(stems.isDone))
        // All of it is there: the next time is ready at once, with nothing left to do.
        separator.follow(a, level: 1, at: 0)
        separator.follow(a, level: 0, at: 0)
        #expect(separator.status == .ready)
        #expect(try await settles(counts, at: segments))
    }

    @Test("Off stops the work, on takes it up where it was")
    @MainActor func pausing() async throws {
        let (separator, counts) = makeSeparator()
        let a = try song("a")
        separator.follow(a, level: 0, at: 0)
        while counts.withLock({ $0.splits }) < 1 { try await Task.sleep(for: .milliseconds(5)) }
        separator.follow(a, level: 1, at: 0)
        try await Task.sleep(for: .seconds(1.5))
        let paused = counts.withLock { $0.splits }
        #expect(paused < segments)
        separator.follow(a, level: 0, at: 0)
        #expect(try await settles(counts, at: segments))
    }

    @Test("A song still loading gives way to the one asked for instead")
    @MainActor func changing() async throws {
        let (separator, counts) = makeSeparator(fetchTakes: .milliseconds(400))
        let a = try song("a"), b = try song("b"), c = try song("c")
        let mixer = separator.mixer(for: "c", offset: 0)
        separator.follow(a, next: b, level: 0, at: 0)
        try await Task.sleep(for: .milliseconds(100))
        separator.follow(c, next: a, level: 0, at: 0)
        try await Task.sleep(for: .milliseconds(100))
        separator.follow(c, next: b, level: 0, at: 0)
        #expect(try await settles(counts, at: segments * 2))
        #expect(counts.withLock { $0.fetched.filter { $0 == "c" } } == ["c"])
        #expect(counts.withLock { $0.fetched.last } == "b")
        #expect(mixer.given.map { $0.isDone(0) } == true)
    }

    @Test("Back to a song whose item still plays, its split is taken up rather than made again")
    @MainActor func returning() async throws {
        let (separator, counts) = makeSeparator()
        let a = try song("a"), b = try song("b")
        let mixer = separator.mixer(for: "a", offset: 0)
        separator.follow(a, level: 0, at: 0)
        #expect(try await settles(counts, at: segments))
        separator.follow(b, level: 0, at: 0)
        #expect(try await settles(counts, at: segments * 2))
        separator.follow(a, level: 0, at: 0)
        #expect(separator.status == .ready)
        #expect(try await settles(counts, at: segments * 2))
        #expect(mixer.given != nil && counts.withLock { $0.fetched } == ["a", "b"])
    }

    @Test("A song whose file can't be had at first is asked for again, and heard")
    @MainActor func retrying() async throws {
        let counts = OSAllocatedUnfairLock(initialState: 0)
        let separator = VocalSeparator(fetch: { _ in
            let attempt = counts.withLock { $0 += 1; return $0 }
            if attempt == 1 { throw VocalError.unreadable }
            // The second arrives but turns out broken; the third is whole.
            if attempt == 2 { return try await VocalStems.open(Self.silence()) { throw VocalError.unreadable } }
            return VocalStems(interleaved: [Int16](repeating: 1000, count: 44_100 * 2 * 10))
        }, makeSplitter: { _ in
            try VocalSplitter { spectrum in
                let mask = try MLMultiArray(shape: spectrum.shape, dataType: .float16)
                memset(mask.dataPointer, 0, mask.count * 2)
                return mask
            }
        })
        let mixer = separator.mixer(for: "a", offset: 0)
        separator.follow(try song("a"), level: 0, at: 0)
        for _ in 0..<160 where mixer.given?.isComplete != true { try await Task.sleep(for: .milliseconds(50)) }
        #expect(counts.withLock { $0 } == 3 && mixer.given?.isComplete == true)
        #expect(separator.status != .unavailable)
    }

    /// Two seconds of nothing as a file, too short to split from.
    private static func silence() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).wav")
        let file = try AVAudioFile(forWriting: url, settings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 44_100.0,
                                                              AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16])
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 88_200))
        buffer.frameLength = 88_200
        try file.write(from: buffer)
        return url
    }
}
