import SwiftUI

/// The steps the lead vocals are turned down in, for a remote and a menu alike.
///
/// Every one names the vocals and says how much of them is left, in the same words wherever it
/// shows. The raw value is what the samples are multiplied by, and the share is how loud the voice
/// then seems in the song, after the model of partial loudness behind ANSI S3.4 (Moore, Glasberg
/// and Baer): over nine excerpts of songs, half took 5.4 decibels off, give or take 1.5, and a
/// quarter 10. The rule of ten decibels for half as loud is for a sound on its own; a band covers
/// a quieter voice sooner.
enum VocalLevel: Double, CaseIterable, Identifiable {
    case original = 1, half = 0.54, quarter = 0.32, off = 0

    var id: Double { rawValue }

    var title: Text {
        switch self {
        case .original: Text("Original Vocals")
        case .half: Self.title(0.5)
        case .quarter: Self.title(0.25)
        case .off: Text("Vocals Off")
        }
    }

    private static func title(_ share: Double) -> Text {
        Text("Vocals") + Text(verbatim: " ") + Text(share, format: .percent)
    }

    /// The step nearest a level another device may have set.
    init(nearest level: Double) {
        self = Self.allCases.min { abs($0.rawValue - level) < abs($1.rawValue - level) } ?? .original
    }
}

/// What the song is doing about its singer, in words: what is heard now, never only what was
/// asked for.
struct VocalStatusLabel: View {
    let player: AudioPlayer
    @State private var separator = VocalSeparator.shared

    private var level: VocalLevel { VocalLevel(nearest: player.vocalLevel) }
    private var works: Bool { level != .original && !separator.isHeard && separator.status != .unavailable }

    var body: some View {
        Label {
            if level == .original || player.remote != nil || separator.isHeard {
                level.title
            } else {
                switch separator.status {
                case .settingUp(let done):
                    Text("First-time karaoke setup…") + Text(verbatim: " ") + Text(done, format: .percent.precision(.fractionLength(0)))
                case .unavailable: Text("Vocals can't be removed here")
                default: Text("Preparing this song…")
                }
            }
        } icon: {
            Image(systemName: separator.isHeard ? "music.mic.circle.fill" : "music.mic")
                .contentTransition(.symbolEffect(.replace))
                .symbolEffect(.pulse, isActive: works)
        }
        .monospacedDigit()
        .animation(.easeInOut(duration: 0.3), value: separator.isHeard)
    }
}

/// The steps as a menu's choices.
struct VocalsPicker: View {
    @Bindable var player: AudioPlayer

    var body: some View {
        Picker("Vocals", selection: Binding(get: { VocalLevel(nearest: player.vocalLevel) },
                                            set: { player.vocalLevel = $0.rawValue })) {
            ForEach(VocalLevel.allCases) { $0.title.tag($0) }
        }
    }
}
