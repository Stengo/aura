import SwiftUI

/// The Apple TV app's entry point: the iPhone's engine under an interface made for the
/// remote, three metres from the screen.
@main
struct AuraTVApp: App {
    @State private var serverManager = ServerManager.shared
    @State private var player = AudioPlayer.shared

    var body: some Scene {
        WindowGroup {
            TVRootView()
                .environment(serverManager)
                .environment(player)
                .preferredColorScheme(.dark)
                .task {
                    #if DEBUG
                    // Screenshots in the simulator: `-tvDemo` connects the public demo server.
                    if CommandLine.arguments.contains("-tvDemo"), serverManager.servers.isEmpty {
                        serverManager.addServer(ServerConfig(url: "https://demo.navidrome.org", username: "demo",
                                                             password: "demo", friendlyName: "demo.navidrome.org"))
                    }
                    // Silent playback, so screenshots of Now Playing make no sound on the Mac.
                    if CommandLine.arguments.contains("-tvMute") { player.volume = 0 }
                    #endif
                    // The iPhone finds this TV and plays on it, as it does on the Mac.
                    RemoteLink.shared.start()
                    guard let server = serverManager.currentServer else { return }
                    await serverManager.testConnection()
                    LibraryIndex.shared.refreshIfNeeded()
                    #if DEBUG
                    // `-tvPlay` starts random songs, to see Now Playing without the remote.
                    if CommandLine.arguments.contains("-tvPlay"),
                       let songs = try? await SubsonicClient.shared.getRandomSongs(server: server, size: 20) {
                        TVPlayback.shared.play(songs, source: .search(query: ""))
                    }
                    // `-tvWatch` logs every two seconds what the player is really doing.
                    if CommandLine.arguments.contains("-tvWatch") {
                        let frames = FrameWatch()
                        Task { while true {
                            AppLogger.shared.log("👀 \(player.debugState) | \(frames.report()) | vocals \(player.vocalLevel) \(VocalSeparator.shared.status) | heat \(ProcessInfo.processInfo.thermalState.rawValue)")
                            try? await Task.sleep(for: .seconds(2))
                        } }
                    }
                    // `-tvSongs "name"` plays what the server finds under a name, an artist's songs for one.
                    if let i = CommandLine.arguments.firstIndex(of: "-tvSongs"), i + 1 < CommandLine.arguments.count,
                       let songs = try? await SubsonicClient.shared.search3(server: server, query: CommandLine.arguments[i + 1]).song {
                        TVPlayback.shared.play(songs, source: .search(query: CommandLine.arguments[i + 1]))
                    }
                    // `-tvVocals N` turns the vocals down to N, 0...1, to hear karaoke without the remote.
                    if let i = CommandLine.arguments.firstIndex(of: "-tvVocals"), i + 1 < CommandLine.arguments.count,
                       let level = Double(CommandLine.arguments[i + 1]) { player.vocalLevel = level }
                    // `-tvSeek N` jumps N seconds in, so the lyrics show mid-song (the simulator plays no audio).
                    let args = CommandLine.arguments
                    if let i = args.firstIndex(of: "-tvSeek"), i + 1 < args.count, let t = TimeInterval(args[i + 1]) {
                        try? await Task.sleep(for: .seconds(5))
                        player.seek(to: t)
                    }
                    // `-tvToggle N` turns the vocals off and on twenty times, N seconds after the start.
                    if let i = args.firstIndex(of: "-tvToggle"), i + 1 < args.count, let t = TimeInterval(args[i + 1]) {
                        try? await Task.sleep(for: .seconds(t))
                        for round in 1...20 {
                            player.vocalLevel = 1
                            try? await Task.sleep(for: .milliseconds(round % 4 == 0 ? 1500 : 250))
                            player.vocalLevel = 0
                            try? await Task.sleep(for: .milliseconds(round % 4 == 0 ? 1500 : 250))
                            AppLogger.shared.log("🎤 Toggled \(round)×, \(os_proc_available_memory() >> 20) MB free, \(VocalSeparator.shared.status), out: \(VocalSeparator.shared.isHeard)")
                        }
                    }
                    // `-tvSkip N` goes to the next song N seconds after the start.
                    if let i = args.firstIndex(of: "-tvSkip"), i + 1 < args.count, let t = TimeInterval(args[i + 1]) {
                        // `-tvSkips M` does it M times.
                        let times = args.firstIndex(of: "-tvSkips").flatMap { $0 + 1 < args.count ? Int(args[$0 + 1]) : nil } ?? 1
                        for _ in 0..<times {
                            try? await Task.sleep(for: .seconds(t))
                            player.next()
                        }
                    }
                    #endif
                }
        }
    }
}

#if DEBUG
/// Counts the frames the main thread was late for, which is where an animation stutters.
@MainActor
private final class FrameWatch: NSObject {
    private var link: CADisplayLink?
    private var last: CFTimeInterval = 0, frames = 0, late = 0, worst: CFTimeInterval = 0

    override init() {
        super.init()
        link = CADisplayLink(target: self, selector: #selector(tick))
        link?.add(to: .main, forMode: .common)
    }

    @objc private func tick(_ link: CADisplayLink) {
        let gap = link.timestamp - last
        if last > 0 { frames += 1; worst = max(worst, gap); if gap > link.duration * 1.5 { late += 1 } }
        last = link.timestamp
    }

    func report() -> String {
        defer { frames = 0; late = 0; worst = 0 }
        return "frames \(frames), late \(late), worst \(Int(worst * 1000)) ms"
    }
}
#endif

/// Starting playback from any page: the queue handed to the player, and Now Playing brought up
/// over everything, as the TV's own music app does.
@MainActor
@Observable
final class TVPlayback {
    static let shared = TVPlayback()
    var showNowPlaying = false

    func play(_ songs: [Song], from index: Int = 0, source: PlaybackSource, shuffled: Bool = false) {
        guard !songs.isEmpty else { return }
        let player = AudioPlayer.shared
        let list = shuffled ? songs.shuffled() : songs
        let start = shuffled ? 0 : min(index, list.count - 1)
        player.playSong(list[start], fromQueue: list, startIndex: start, source: source)
        showNowPlaying = true
    }
}

struct TVRootView: View {
    @State private var serverManager = ServerManager.shared
    @State private var player = AudioPlayer.shared
    @State private var playback = TVPlayback.shared
    @State private var tab = TVRootView.launchTab

    var body: some View {
        Group {
            if serverManager.currentServer == nil {
                TVSetupView()
            } else {
                tabs
            }
        }
        .background(TVBackground())
        .fullScreenCover(isPresented: $playback.showNowPlaying) {
            TVNowPlayingView()
        }
    }

    private var tabs: some View {
        TabView(selection: $tab) {
            Tab("Home", systemImage: "house", value: 0) {
                NavigationStack { TVHomeView().tvDestinations() }
            }
            Tab("Library", systemImage: "square.stack", value: 1) {
                NavigationStack { TVLibraryView().tvDestinations() }
            }
            Tab(value: 2, role: .search) {
                NavigationStack { TVSearchView().tvDestinations() }
            }
            if player.currentSong != nil {
                Tab("Now Playing", systemImage: "waveform", value: 3) {
                    TVNowPlayingTab()
                }
            }
            // The icon alone, like Search: with five named tabs the bar ran past its edge.
            Tab(value: 4) {
                NavigationStack { TVSettingsView() }
            } label: {
                Image(systemName: "gearshape").accessibilityLabel("Settings")
            }
        }
    }

    /// `-tvTab N` opens on tab N in debug builds, for screenshots in the simulator.
    private static var launchTab: Int {
        #if DEBUG
        let args = CommandLine.arguments
        if let i = args.firstIndex(of: "-tvTab"), i + 1 < args.count, let n = Int(args[i + 1]) { return n }
        #endif
        return 0
    }
}

/// The phone's tab-root ground: #121212 with the time-of-day glow across the top.
struct TVBackground: View {
    var body: some View {
        ZStack(alignment: .top) {
            Color.canvas
            TimelineView(.animation(minimumInterval: 1.0 / 30)) { context in
                GlowField(hue: DayHue.hue(at: Date()),
                          time: context.date.timeIntervalSinceReferenceDate,
                          isDark: true)
            }
            .frame(height: 620)
        }
        .ignoresSafeArea()
    }
}

/// The Now Playing tab: a door back into the full-screen player.
struct TVNowPlayingTab: View {
    @State private var player = AudioPlayer.shared

    var body: some View {
        VStack(spacing: 40) {
            if let song = player.currentSong {
                Button { TVPlayback.shared.showNowPlaying = true } label: {
                    CoverArtImage(coverArt: song.displayCoverArt, size: 520, cornerRadius: 12,
                                  placeholderName: song.album ?? song.title)
                }
                .buttonStyle(.card)
                VStack(spacing: 8) {
                    Text(song.title).font(.title2.weight(.semibold))
                    Text(song.artist ?? "").foregroundStyle(.secondary)
                }
                .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
