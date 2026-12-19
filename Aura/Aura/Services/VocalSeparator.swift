import AVFoundation
import Observation
import os

/// The lead vocals of the song playing, turned down or taken out: karaoke from any song.
///
/// The player carries on as ever. Once the voice is turned down, the song's file is split
/// beside it, from the moment playing onwards and faster than it plays, and the item's audio
/// tap swaps in the band with as much of the voice as was asked for. Where the split hasn't
/// got to yet, the original plays.
///
/// One worker does the splitting. It is never cancelled and started over: before each step it
/// looks at what is wanted by then, and it stops when that is nothing. Turning the voice up
/// only pauses it, and what is split stays, so turning it down again takes effect at once.
@Observable
final class VocalSeparator: @unchecked Sendable {
    static let shared = VocalSeparator()

    enum Status: Equatable {
        case off
        /// The device is compiling the model for itself, a minute or two on an Apple TV: once
        /// after an install, an update of Aura or one of the system. What it compiled is kept by
        /// the path the model came from, and an install moves the app and its data alike.
        /// The number is how far it is, 0...1.
        case settingUp(Double)
        case preparing, ready, unavailable
    }

    /// How the current song stands. Main thread only.
    private(set) var status: Status = .off
    /// Whether the voice is turned down in what is playing right now, not merely asked to be:
    /// false while the original still plays. Main thread only.
    private(set) var isHeard = false

    /// Read by the audio thread on every buffer; a lone aligned float, so never half written.
    @ObservationIgnored let level: UnsafeMutablePointer<Float> = {
        let pointer = UnsafeMutablePointer<Float>.allocate(capacity: 1)
        pointer.initialize(to: 1)
        return pointer
    }()

    /// Seconds split ahead of the song before the worker takes its time.
    private static let margin = 8.0

    private struct WeakMixer { weak var mixer: VocalMixer? }

    /// What is wanted and what there is. All of it under one lock, so the worker can't stop
    /// between being looked for and being given more to do.
    private struct State {
        var isOn = false
        var current: Song?
        var next: Song?
        /// Where the song stood when it was asked for, until its tap says where it is.
        var time: TimeInterval = 0
        var stems: [String: VocalStems] = [:]
        var mixers: [WeakMixer] = []
        /// Songs that couldn't be split, not tried again until the voice is next turned down.
        var failed: Set<String> = []
        /// How often a song's file has let us down: a server or a decoder can be busy for a moment.
        var tries: [String: Int] = [:]
        /// The model won't run on this device: nothing to try again.
        var isBroken = false
        var isWorking = false
        /// The song being fetched, dropped when another is wanted instead.
        var fetching: (id: String, task: Task<VocalStems, Error>)?

        var ids: [String] { [current?.id, next?.id].compactMap { $0 } }

        /// The song's stems, from here or from an item still playing them: there is only ever
        /// one set of a song, as its mixer keeps to the first it is given.
        mutating func held(_ id: String) -> VocalStems? {
            if let held = stems[id], !held.isStopped { return held }
            let playing = mixers.lazy.compactMap(\.mixer).first { $0.songId == id && $0.given?.isStopped == false }?.given
            if let playing { stems[id] = playing }
            return playing
        }

        /// Counts a failure of the song, and says whether to leave it at that.
        mutating func failsForGood(_ id: String) -> Bool {
            tries[id, default: 0] += 1
            guard tries[id, default: 0] >= 3 else { return false }
            failed.insert(id)
            return true
        }

        var playhead: Int {
            mixers.last { $0.mixer != nil && $0.mixer?.songId == current?.id }?.mixer?.playhead
                ?? Int(time * VocalStems.sampleRate)
        }
    }

    private enum Step {
        case fetch(Song)
        /// `rests` when nothing is about to play it.
        case split(VocalStems, segment: Int, rests: Bool)
        /// For more of the song to arrive.
        case wait
        /// The song's file turned out unreadable, time and again.
        case giveUp
        /// After a moment, for a file that couldn't be had or read.
        case retry
    }

    @ObservationIgnored private let state = OSAllocatedUnfairLock(uncheckedState: State())
    /// Only the worker touches it.
    @ObservationIgnored private var splitter: VocalSplitter?
    @ObservationIgnored private let fetch: (Song) async throws -> VocalStems
    @ObservationIgnored private let makeSplitter: (@escaping () -> Void) throws -> VocalSplitter

    /// The tests bring their own songs and model.
    init(fetch: @escaping (Song) async throws -> VocalStems = VocalSeparator.fetchFromPlayer,
         makeSplitter: @escaping (@escaping () -> Void) throws -> VocalSplitter = { try VocalSplitter(partLoaded: $0) }) {
        self.fetch = fetch
        self.makeSplitter = makeSplitter
    }

    // MARK: From the player, on the main thread

    /// The level of the voice, the song playing and the one after it. At full level nothing
    /// more is split, but these two songs' stems are kept for when it is turned down again.
    func follow(_ song: Song?, next: Song? = nil, level newLevel: Double, at time: TimeInterval) {
        level.pointee = Float(min(1, max(0, newLevel)))
        let isOn = newLevel < 1 && song != nil
        let (starts, status) = state.withLockUnchecked { state -> (Bool, Status) in
            if isOn, !state.isOn { state.failed = []; state.tries = [:] }
            if state.current?.id != song?.id { state.time = time }
            state.isOn = isOn
            state.current = song
            state.next = next?.id == song?.id ? nil : next
            let ids = state.ids
            for (id, left) in state.stems where !ids.contains(id) { left.stop() }
            state.stems = state.stems.filter { ids.contains($0.key) }
            if let fetching = state.fetching, !ids.contains(fetching.id) { fetching.task.cancel() }
            guard isOn, let song else { return (false, .off) }
            if state.isBroken || state.failed.contains(song.id) { return (false, .unavailable) }
            // Fetched at once, while a piece of the song before is still being split.
            if state.held(song.id) == nil { _ = self.fetchTask(for: song, &state) }
            let isReady = state.held(song.id).map { $0.isDone($0.segment(at: state.playhead)) } ?? false
            let starts = !state.isWorking
            state.isWorking = true
            return (starts, isReady ? .ready : .preparing)
        }
        // A set-up under way goes on saying how far it is.
        if case .settingUp = self.status, status == .preparing {} else if self.status != status { self.status = status }
        if !isOn, isHeard { isHeard = false }
        if starts { Task.detached(priority: .userInitiated) { await self.work() } }
    }

    /// Called as the song plays, to keep `isHeard` true to the sound.
    func refresh(_ songId: String?) {
        let mixer = state.withLockUnchecked { $0.mixers.last { $0.mixer != nil && $0.mixer?.songId == songId }?.mixer }
        let now = level.pointee < 1 && mixer?.isHeard == true
        guard now != isHeard else { return }
        isHeard = now
        AppLogger.shared.log(now ? "🎤 Vocals turned down in what plays" : "🎤 Original vocals playing again")
    }

    /// The part of an item's tap that plays the band. `offset` is where in the song the
    /// item's own clock starts.
    func mixer(for songId: String, offset: TimeInterval) -> VocalMixer {
        let mixer = VocalMixer(songId: songId, offset: offset, level: level)
        state.withLockUnchecked {
            $0.mixers.removeAll { $0.mixer == nil }
            if let stems = $0.held(songId) { mixer.give(stems) }
            $0.mixers.append(WeakMixer(mixer: mixer))
        }
        return mixer
    }

    // MARK: The worker

    /// What to do now, or nil when there is nothing: the worker then ends, and `follow` starts
    /// another once there is.
    private func nextStep() -> Step? {
        state.withLockUnchecked { state in
            let step = Self.step(&state)
            if step == nil { state.isWorking = false }
            return step
        }
    }

    private static func step(_ state: inout State) -> Step? {
        guard state.isOn, !state.isBroken, let song = state.current, !state.failed.contains(song.id) else { return nil }
        guard let playing = state.held(song.id) else { return .fetch(song) }
        var here = state.playhead
        // Before the voice is out, a piece that will have played by the time it is split is skipped.
        if !playing.isDone(playing.segment(at: here)) { here += Int(2 * VocalStems.sampleRate) }
        let next = state.next.flatMap { state.held($0.id) }
        let choice = VocalStems.choose(playing: playing, at: here, next: next)
        if choice == nil, playing.hasFailed {
            playing.stop()
            state.stems[song.id] = nil
            return state.failsForGood(song.id) ? .giveUp : .retry
        }
        // The next song is fetched once this one is all here and safe for now.
        if playing.isComplete || playing.hasFailed, let upcoming = state.next, next == nil, !state.failed.contains(upcoming.id),
           choice.map({ !$0.soon }) ?? true { return .fetch(upcoming) }
        if let choice { return .split(choice.stems, segment: choice.segment, rests: choice.stems !== playing
                || choice.segment * VocalStems.segment > state.playhead + Int(Self.margin * VocalStems.sampleRate)) }
        let isFilling = [playing, next].compactMap { $0 }.contains { !$0.isComplete && !$0.hasFailed }
        return isFilling ? .wait : nil
    }

    private func work() async {
        var slow = 0
        while let step = nextStep() {
            switch step {
            case .fetch(let song):
                await fetchStems(of: song)
            case .wait:
                try? await Task.sleep(for: .milliseconds(50))
            case .retry:
                try? await Task.sleep(for: .seconds(1))
            case .giveUp:
                await reportUnavailable()
            case .split(let stems, let segment, let rests):
                var start = Date()
                do {
                    let splitter = try loadedSplitter()
                    start = Date()
                    try autoreleasepool { try splitter.split(segment, of: stems) }
                    // Slower than the song plays, the voice would come and go. Either the Neural
                    // Engine didn't take the model, which loading it again mends, or this device
                    // has none that can.
                    slow = -start.timeIntervalSinceNow > Double(VocalStems.segment) / VocalStems.sampleRate ? slow + 1 : 0
                    if slow == 2 {
                        AppLogger.shared.log("⚠️ Vocal model running slowly, loading it again")
                        self.splitter = nil
                    } else if slow == 4 {
                        throw VocalError.tooSlow
                    }
                    await report(.ready, if: stems)
                } catch {
                    AppLogger.shared.log("❌ Vocal model doesn't run here: \(error)")
                    splitter = nil
                    state.withLockUnchecked { $0.isBroken = true }
                    await reportUnavailable()
                }
                // Without a breath between pieces nothing is waiting for, an Apple TV gets hot
                // within minutes and slows its whole screen down. It splits twice as fast as the
                // song plays: at this pace it still gets ahead, and once hot it just keeps up.
                if rests {
                    let isHot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
                    let pace = isHot ? 2.0 : 0.8
                    try? await Task.sleep(for: .seconds(min(3, -start.timeIntervalSinceNow * pace)))
                }
            }
        }
    }

    /// The song's fetch under way, or a new one in place of any other.
    private func fetchTask(for song: Song, _ state: inout State) -> Task<VocalStems, Error> {
        if let fetching = state.fetching {
            if fetching.id == song.id, !fetching.task.isCancelled { return fetching.task }
            fetching.task.cancel()
        }
        let task = Task.detached(priority: .userInitiated) { [fetch] in try await fetch(song) }
        state.fetching = (song.id, task)
        return task
    }

    private func fetchStems(of song: Song) async {
        let task = state.withLockUnchecked { state in
            let task = self.fetchTask(for: song, &state)
            // Asked for a moment ago, it may already be unwanted.
            if !state.ids.contains(song.id) { task.cancel() }
            return task
        }
        let result = await task.result
        if case .failure(let error) = result, !task.isCancelled {
            AppLogger.shared.log("⚠️ Song not fetched for its vocals: \(song.title): \(error)")
            // Before it is asked for again.
            try? await Task.sleep(for: .seconds(1))
        }
        let failure = state.withLockUnchecked { state -> Error? in
            if state.fetching?.task == task { state.fetching = nil }
            guard state.ids.contains(song.id) else {
                if case .success(let stems) = result { stems.stop() }
                return nil
            }
            switch result {
            case .success(let stems):
                state.stems[song.id] = stems
                for entry in state.mixers where entry.mixer?.songId == song.id { entry.mixer?.give(stems) }
                return nil
            case .failure(let error):
                // Dropped for another song and wanted again since: the next step asks anew.
                if error is CancellationError || task.isCancelled { return nil }
                // Too long stays too long.
                if case VocalError.tooLong = error { state.failed.insert(song.id); return error }
                return state.failsForGood(song.id) ? error : nil
            }
        }
        if let failure {
            AppLogger.shared.log("❌ Vocals not split: \(song.title): \(failure)")
            await reportUnavailable()
        }
    }

    /// The model, loaded on first use.
    private func loadedSplitter() throws -> VocalSplitter {
        if let splitter { return splitter }
        let began = Date()
        // Compiled before, it loads within a moment, and there is nothing to explain.
        let progress = SetUpProgress()
        let notice = Task { @MainActor [weak self] in
            try await Task.sleep(for: .seconds(1.5))
            while !Task.isCancelled {
                if let self, self.status != .off, self.status != .unavailable { self.status = .settingUp(progress.fraction) }
                try await Task.sleep(for: .seconds(0.5))
            }
        }
        defer { notice.cancel() }
        // At the priority of the work waiting for it: lower kept the device livelier, but made a
        // minute of compiling into ten.
        let loaded = try makeSplitter { progress.partLoaded() }
        splitter = loaded
        AppLogger.shared.log(String(format: "🎤 Vocal model loaded in %.1f s", -began.timeIntervalSinceNow))
        Task { @MainActor [weak self] in
            notice.cancel()
            if let self, case .settingUp = self.status { self.status = .preparing }
        }
        return loaded
    }

    /// A song's audio as the player has it, decoded for splitting.
    static func fetchFromPlayer(_ song: Song) async throws -> VocalStems {
        guard !song.isPreview, let server = ServerManager.shared.currentServer else { throw VocalError.unreadable }
        if let seconds = song.duration, Double(seconds) > VocalStems.longest { throw VocalError.tooLong }
        let bitRate = AppSettings.shared.effectiveStreamingQuality.bitRate
        let opening = await AudioCacheManager.shared.opening(of: song, server: server, bitRate: bitRate)
        try Task.checkCancellation()
        return try await VocalStems.open(opening) {
            guard let file = await AudioCacheManager.shared.settledCopy(of: song, server: server, bitRate: bitRate)
            else { throw Task.isCancelled ? CancellationError() : VocalError.unreadable }
            return file
        }
    }

    /// Ready, if it is the song playing that just got further.
    @MainActor private func report(_ new: Status, if stems: VocalStems) {
        let isCurrent = state.withLockUnchecked { state in
            state.isOn && state.current.map { state.stems[$0.id] === stems } == true
        }
        if isCurrent, status != new { status = new }
    }

    @MainActor private func reportUnavailable() {
        let isOver = state.withLockUnchecked { state in
            state.isOn && (state.isBroken || state.current.map { state.failed.contains($0.id) } == true)
        }
        if isOver { status = .unavailable }
    }
}

/// How far the model's first compile is. Core ML says nothing until a part is done, so the steps
/// between are judged by how long each part takes on an Apple TV, and by how the parts before
/// went on this device. It slows down rather than claim to be done early, and never quite stops.
final class SetUpProgress: Sendable {
    /// Each part's share of the whole, and the whole on a cool Apple TV 4K (2022).
    private static let shares = [0.23, 0.21, 0.22, 0.34]
    private static let seconds = 75.0

    private struct State { var done = 0, since: Date, pace = 1.0 }
    private let state: OSAllocatedUnfairLock<State>

    init(at now: Date = Date()) { state = OSAllocatedUnfairLock(initialState: State(since: now)) }

    func partLoaded(at now: Date = Date()) {
        state.withLock {
            guard $0.done < Self.shares.count else { return }
            $0.pace = max(0.1, now.timeIntervalSince($0.since) / (Self.shares[$0.done] * Self.seconds))
            $0.done += 1
            $0.since = now
        }
    }

    var fraction: Double { fraction(at: Date()) }

    func fraction(at now: Date) -> Double {
        let state = state.withLock { $0 }
        let before = Self.shares.prefix(state.done).reduce(0, +)
        guard state.done < Self.shares.count else { return 1 }
        let share = Self.shares[state.done]
        let through = now.timeIntervalSince(state.since) / (share * Self.seconds * state.pace)
        return before + share * (1 - exp(-1.2 * through))
    }
}
