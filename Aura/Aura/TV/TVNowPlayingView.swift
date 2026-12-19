import CoreImage.CIFilterBuiltins
import SwiftUI

/// Now Playing, full screen: the cover blurred across the whole screen as on the iPhone, the
/// cover and controls on the left, the lyrics following the song on the right.
struct TVNowPlayingView: View {
    @State private var player = AudioPlayer.shared
    @FocusState private var focus: Control?
    @AppStorage(RemoteLink.tvLyricsKey) private var showLyrics = true
    /// Left alone, the screen keeps only the cover, the song and the lyrics: a picture for the room.
    @State private var idle = false
    @State private var lastInput = Date()
    @State private var showQueue = false
    private static let idleDelay: TimeInterval = 5
    private static let queueWidth: CGFloat = 760

    private enum Control: Hashable { case like, shuffle, previous, playPause, next, repeatMode, lyrics, queue, vocals
        /// The whole screen, focused while the controls are away so a press brings them back.
        case surface }

    var body: some View {
        ZStack {
            TVArtworkBackdrop(coverArt: player.currentSong?.displayCoverArt)
            // Cover and lyrics as one centred group, the same room on either side of the screen.
            HStack(alignment: .center, spacing: 120) {
                controls
                if hasLyrics && !showQueue {
                    TVLyricsView().frame(width: 820, height: 640)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            // The queue pushes the cover aside instead of covering it.
            .padding(.trailing, showQueue ? Self.queueWidth : 0)
            .disabled(showQueue)

            // Up Next slides in from the right edge, over the lyrics, as on the Mac.
            if showQueue {
                TVUpNextView { showQueue = false }
                    .frame(width: Self.queueWidth)
                    .frame(maxHeight: .infinity)
                    .background(.black.opacity(0.6))
                    .background(.ultraThinMaterial)
                    .frame(maxWidth: .infinity, alignment: .trailing)
                    .transition(.move(edge: .trailing))
                    .focusSection()
                    .onExitCommand { showQueue = false }
            }

            // Takes the focus while the controls are away, so any press brings them back. A layer
            // of its own, there only then: around the controls, it held the focus and no press
            // could move between them.
            if idle {
                Color.clear
                    .contentShape(Rectangle())
                    .focusable()
                    .focused($focus, equals: .surface)
                    .focusEffectDisabled()
                    .onTapGesture { poke() }
                    .onMoveCommand { _ in poke() }
            }
        }
        .onPlayPauseCommand { poke(); player.togglePlayPause() }
        .onAppear {
            focus = .playPause
            #if DEBUG
            // `-tvQueue` opens Up Next, for screenshots in the simulator.
            if CommandLine.arguments.contains("-tvQueue") { showQueue = true }
            #endif
        }
        // Moving between the controls keeps them up. Their own going takes the focus too: that
        // isn't anyone at the remote.
        .onChange(of: focus) { if !idle { lastInput = Date() } }
        .task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                // With a menu open none of the controls has the focus: fading them would take the
                // menu away mid-choice.
                if !idle, !showQueue, focus != nil, Date().timeIntervalSince(lastInput) > Self.idleDelay {
                    idle = true
                    // Once the layer that takes it is there.
                    DispatchQueue.main.async { focus = .surface }
                }
            }
        }
        .animation(.easeInOut(duration: 0.6), value: idle)
        .animation(.easeInOut(duration: 0.4), value: hasLyrics)
        .animation(.easeInOut(duration: 0.35), value: showQueue)
        .onChange(of: showQueue) { _, open in if !open { lastInput = Date(); focus = .queue } }
    }

    private var lyricsAvailable: Bool { !player.lyrics.isEmpty && !player.lyricsAreInstrumental }
    private var hasLyrics: Bool { showLyrics && lyricsAvailable }

    private func poke() {
        lastInput = Date()
        guard idle else { return }
        idle = false
        // Once the controls are back: before that there is no button to focus, and the focus went
        // to whichever was nearest.
        DispatchQueue.main.async { focus = .playPause }
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 34) {
            CoverArtImage(coverArt: player.currentSong?.displayCoverArt, size: 560, cornerRadius: 16,
                          placeholderName: player.currentSong?.album ?? player.currentSong?.title)
                .shadow(color: .black.opacity(0.5), radius: 40, y: 20)
                .id(player.currentSong?.id)
                .transition(.opacity)

            VStack(spacing: 6) {
                Text(player.currentSong?.title ?? "").font(.system(size: 40, weight: .bold))
                Text(player.currentSong?.artist ?? "").font(.system(size: 30)).foregroundStyle(.white.opacity(0.7))
            }
            .lineLimit(1)
            .frame(width: 560)

            if !idle {
                TVSongProgress().frame(width: 560)
                    .transition(.opacity)

                // Three either side of play/pause, so it stands at the centre. The heart is a
                // long press on play/pause, as the TV's own music app keeps it off the row.
                HStack(spacing: 6) {
                    transport("quote.bubble", .lyrics, on: showLyrics && lyricsAvailable) { showLyrics.toggle() }
                    transport("shuffle", .shuffle, on: player.isShuffled) { player.toggleShuffle() }
                    transport("backward.fill", .previous) { player.previous() }
                    transport(player.isPlaying ? "pause.fill" : "play.fill", .playPause) { player.togglePlayPause() }
                        .contextMenu {
                            Button(player.currentSong?.isStarred == true ? "Unfavorite" : "Favorite",
                                   systemImage: player.currentSong?.isStarred == true ? "heart.slash" : "heart") {
                                player.toggleFavorite()
                            }
                        }
                    transport("forward.fill", .next) { player.next() }
                    transport(player.repeatMode.systemImage, .repeatMode, on: player.repeatMode != .off) { player.cycleRepeat() }
                    transport("list.bullet", .queue) { showQueue = true }
                }
                .focusSection()
                .transition(.opacity)

                // Reached by a press down from any button of the row, not only those right above it.
                vocals
                    .frame(width: 560)
                    .focusSection()
                    .transition(.opacity)
            } else if player.vocalLevel < 1 {
                // Stays when the controls leave: a singer has to know whether the voice is gone.
                VocalStatusLabel(player: player)
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.6))
                    .lineLimit(1)
                    .frame(width: 560)
                    .transition(.opacity)
            }
        }
    }

    /// Karaoke: how much of the singer is left. Named rather than a glyph in the row above,
    /// as it says what is heard: the original while the split catches up, or the song without its voice.
    private var vocals: some View {
        Menu {
            VocalsPicker(player: player)
        } label: {
            VocalStatusLabel(player: player)
            .font(.system(size: 24, weight: .semibold))
            .lineLimit(1)
            .padding(.horizontal, 24)
            .frame(height: 56)
        }
        .buttonStyle(TVQuietButtonStyle(dimmed: player.vocalLevel == 1, shape: AnyShape(Capsule())))
        .focused($focus, equals: .vocals)
        .onChange(of: player.vocalLevel) { poke() }
    }

    private func transport(_ symbol: String, _ control: Control, on: Bool? = nil, action: @escaping () -> Void) -> some View {
        Button {
            poke(); action()
        } label: {
            Image(systemName: symbol)
                .font(.system(size: control == .playPause ? 34 : 24, weight: .semibold))
                .frame(width: control == .playPause ? 80 : 60, height: control == .playPause ? 80 : 60)
                .contentTransition(.symbolEffect(.replace))
        }
        .buttonStyle(TVQuietButtonStyle(dimmed: on == false))
        .focused($focus, equals: control)
    }
}

/// What plays next: tap a song to jump to it, hold it to take it out of the queue.
private struct TVUpNextView: View {
    let close: () -> Void
    @State private var player = AudioPlayer.shared
    @FocusState private var focused: Int?

    private var upcoming: [(index: Int, song: Song)] {
        let start = player.queueIndex + 1
        guard start < player.queue.count else { return [] }
        return (start..<player.queue.count).map { ($0, player.queue[$0]) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 30) {
            HStack {
                Text("Up Next").font(.system(size: 48, weight: .bold))
                Spacer()
                if !upcoming.isEmpty { Button("Clear") { player.clearUpNext() } }
            }
            if upcoming.isEmpty {
                Text("Nothing queued").font(.system(size: 30)).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(spacing: 8) {
                        ForEach(upcoming, id: \.index) { item in
                            TVSongRow(song: item.song, showsArtwork: true) {
                                player.playSong(item.song, fromQueue: player.queue, startIndex: item.index, source: .queue)
                                close()
                            }
                            .focused($focused, equals: item.index)
                            .contextMenu {
                                Button("Remove", systemImage: "minus.circle", role: .destructive) {
                                    player.removeFromQueue(at: item.index)
                                }
                            }
                        }
                    }
                    .padding(.vertical, 20)
                }
                // Songs fade out at the bottom edge, where the list carries on.
                .mask(LinearGradient(stops: [.init(color: .black, location: 0.92), .init(color: .clear, location: 1)],
                                     startPoint: .top, endPoint: .bottom))
            }
        }
        .padding(.horizontal, 60)
        .padding(.vertical, 70)
        // Opens on the next song rather than on Clear.
        .onAppear { focused = upcoming.first?.index }
    }
}

/// A transport button that stays out of the picture: a bare glyph, its circle only showing under focus,
/// so the screen reads as the cover and the lyrics when no one is holding the remote.
private struct TVQuietButtonStyle: ButtonStyle {
    var dimmed = false
    var shape = AnyShape(Circle())
    @Environment(\.isFocused) private var focused

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(.white.opacity(focused ? 1 : dimmed ? 0.3 : 0.6))
            .background(shape.fill(.white.opacity(focused ? 0.18 : 0)))
            .scaleEffect(configuration.isPressed ? 0.94 : focused ? 1.1 : 1)
            .animation(.easeOut(duration: 0.2), value: focused)
    }
}

/// The position of the song playing, in a view of its own: it moves ten times a second, and read
/// from the whole screen's, it had all of that drawn again each time.
private struct TVSongProgress: View {
    @State private var player = AudioPlayer.shared
    var body: some View { TVProgress(time: player.currentTime, duration: player.duration) }
}

/// The song's position: a thin bar with the time gone and the time left under it.
struct TVProgress: View {
    let time: TimeInterval
    let duration: TimeInterval

    var body: some View {
        VStack(spacing: 10) {
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(.white.opacity(0.22))
                    Capsule().fill(.white)
                        .frame(width: geo.size.width * fraction)
                }
            }
            .frame(height: 8)
            HStack {
                Text(Self.format(time))
                Spacer()
                Text("-" + Self.format(max(0, duration - time)))
            }
            .font(.system(size: 22, weight: .medium).monospacedDigit())
            .foregroundStyle(.white.opacity(0.6))
        }
    }

    private var fraction: CGFloat {
        guard duration > 0 else { return 0 }
        return CGFloat(min(1, max(0, time / duration)))
    }

    private static func format(_ seconds: TimeInterval) -> String {
        let total = Int(seconds.isFinite ? seconds : 0)
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

/// The phone's Now Playing ground: the cover, enlarged past the screen's edges and blurred, under
/// a dark veil so white text reads on any picture.
///
/// One finished picture per cover. Blurred and veiled live, it was worked out anew for every frame
/// anything above it moved, which the Apple TV couldn't keep up with while it split a song.
struct TVArtworkBackdrop: View {
    let coverArt: String?
    @State private var picture: CGImage?
    @State private var shown: String?

    var body: some View {
        ZStack {
            Color.canvas
            if let picture {
                Image(decorative: picture, scale: 1)
                    .resizable()
                    .interpolation(.high)
                    .id(shown)
                    .transition(.opacity)
            }
        }
        .animation(.easeInOut(duration: 0.8), value: shown)
        .ignoresSafeArea()
        .task(id: coverArt) {
            var cover: PlatformImage?
            if let coverArt {
                cover = ArtworkCache.shared.cachedImageAnySize(forCoverArt: coverArt)
                let size = ArtworkCache.thumbSize
                if cover == nil { cover = await ArtworkCache.shared.fetchImage(coverArt: coverArt, requestSize: size, key: "\(coverArt)_\(size)") }
            }
            let source = cover?.cgImage ?? ImageRenderer(content: PlaceholderCoverView(
                seed: coverArt ?? "music", kind: .generic, size: Self.side, cornerRadius: 0)).cgImage
            guard let source, !Task.isCancelled else { return }
            let made = await Task.detached(priority: .userInitiated) { Self.make(from: source) }.value
            guard let made, !Task.isCancelled else { return }
            picture = made
            shown = coverArt ?? ""
        }
    }

    /// The side the cover is worked on at; the screen shows its middle, a little enlarged.
    private static let side: CGFloat = 640

    private nonisolated static func make(from cover: CGImage) -> CGImage? {
        let side: CGFloat = 640
        let image = CIImage(cgImage: cover)
        let square = image.transformed(by: CGAffineTransform(scaleX: side / image.extent.width, y: side / image.extent.height))
        let visible = CGSize(width: side / 1.3, height: side / 1.3 * 9 / 16)
        let blurred = square.clampedToExtent()
            .applyingGaussianBlur(sigma: side * 0.036)
            .applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 1.3])
            // The dark veil white text needs.
            .applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 0.58, y: 0, z: 0), "inputGVector": CIVector(x: 0, y: 0.58, z: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: 0.58)
            ])
            .cropped(to: CGRect(x: (side - visible.width) / 2, y: (side - visible.height) / 2, width: visible.width, height: visible.height).integral)
        // In sRGB, as the screen blends: worked out in linear light the veil would come out lighter.
        let context = CIContext(options: [.workingColorSpace: CGColorSpace(name: CGColorSpace.sRGB) as Any])
        return context.createCGImage(blurred, from: blurred.extent)
    }
}

/// The lyrics, the sung line white, the others dim, scrolling with the song.
///
/// Finished lines that only move and fade: scrolled in a scroll view with their colour fading,
/// every frame of a line change laid out and drew the text again.
struct TVLyricsView: View {
    @State private var player = AudioPlayer.shared
    @State private var currentIndex: Int?
    /// The top of each line, from the top of the first.
    @State private var tops: [Int: CGFloat] = [:]
    /// The lines move this long before the words are sung, so the eye is there when they start.
    private static let lead: TimeInterval = 0.3

    var body: some View {
        let synced = player.lyrics.contains { $0.time != nil }, focus = currentIndex ?? 0
        Group {
            // Timed lines fade out on their own, two from the one sung.
            if synced { lines(synced: true, focus: focus) } else { lines(synced: false, focus: focus).mask { edges } }
        }
        .background(TVLyricClock { track(synced) })
        .onChange(of: player.currentSong?.id) { currentIndex = nil; tops = [:] }
    }

    private func lines(synced: Bool, focus: Int) -> some View {
        Color.clear
            .overlay(alignment: .topLeading) {
                GeometryReader { geo in
                    VStack(alignment: .leading, spacing: 30) {
                        ForEach(Array(player.lyrics.enumerated()), id: \.element.id) { index, line in
                            TVLyricLine(text: line.text, synced: synced, distance: min(3, abs(index - focus)))
                                .equatable()
                                .onGeometryChange(for: CGFloat.self) { ($0.frame(in: .named("lines")).minY + 0.25).rounded() } action: {
                                    // Whole points, and only news: measured while the lines move, the last
                                    // digits differ each time, and each one would move them again. The
                                    // quarter keeps clear of halves, where most lines lie: those rounded
                                    // up and down by turns, and the lines hopped back as they moved.
                                    if tops[index] != $0 { tops[index] = $0 }
                                }
                        }
                    }
                    .coordinateSpace(.named("lines"))
                    .fixedSize(horizontal: false, vertical: true)
                    // Every sung line begins at the same height, however many rows it takes: centred,
                    // the place to read from jumped with each line's length.
                    .modifier(TVLyricShift(y: geo.size.height * (synced ? 0.3 : 0.5) - (tops[focus] ?? 0)))
                    .animation(TVLyricLine.change, value: focus)
                    .id(player.currentSong?.id)
                }
            }
    }

    private var edges: some View {
        VStack(spacing: 0) {
            LinearGradient(colors: [.clear, .white], startPoint: .top, endPoint: .bottom).frame(height: 120)
            Color.white
            LinearGradient(colors: [.white, .clear], startPoint: .top, endPoint: .bottom).frame(height: 120)
        }
    }

    private func track(_ synced: Bool) {
        let time = player.lyricsTime + (synced ? Self.lead : 0)
        // Lines without times drift past evenly over the song: nothing on a TV scrolls them by hand.
        let index = synced ? player.lyrics.lastIndex { ($0.time ?? .infinity) <= time }
            : player.duration > 0 ? min(player.lyrics.count - 1, Int(time / player.duration * Double(player.lyrics.count))) : nil
        if index != currentIndex { currentIndex = index }
    }
}

/// The song's clock for the lyrics, in a view of its own: read from the lyrics', each tenth of a
/// second went through every line of the song.
private struct TVLyricClock: View {
    let tick: () -> Void
    @State private var player = AudioPlayer.shared
    var body: some View { Color.clear.onChange(of: player.currentTime) { tick() } }
}

/// One line, drawn again only when its place changes: three lines from the one sung it is out of
/// sight, and nothing further off moves.
private struct TVLyricLine: View, Equatable {
    let text: String
    let synced: Bool
    let distance: Int

    static let change = Animation.spring(response: 0.7, dampingFraction: 1)

    var body: some View {
        Text(text)
            .font(.system(size: 64, weight: .bold))
            // The line sung white, two either side of it dim, the rest gone. All one size: growing,
            // its words slid sideways while the line moved up, and no word could be followed.
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, alignment: .leading)
            .opacity(synced ? (distance == 0 ? 1 : distance == 1 ? 0.35 : distance == 2 ? 0.15 : 0) : 0.85)
            .animation(Self.change, value: distance)
    }
}

/// Where the lines stand, worked out anew for each frame of a move.
private struct TVLyricShift: ViewModifier, Animatable {
    var y: CGFloat
    nonisolated var animatableData: CGFloat { get { y } set { y = newValue } }
    func body(content: Content) -> some View { content.offset(y: y) }
}
