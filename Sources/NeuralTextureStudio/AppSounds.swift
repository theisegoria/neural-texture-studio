import AVFAudio
import Foundation

/// The app's interface sound cues. Each plays `Resources/Sounds/<rawValue>.caf` (or `.wav`) when bundled.
enum UICue: String, CaseIterable, Sendable {
    case `import`, trainingStarted, trainingComplete, queueComplete, exportComplete, error
}

/// Plays prepared cue files. The app uses `PreparedAudioPlayer`; tests and previews use a silent one.
@MainActor protocol CuePlayer: AnyObject {
    /// Loads and prepares a cue's file; returns false when it cannot be played.
    func prepare(_ cue: UICue, url: URL) -> Bool
    func play(_ cue: UICue, volume: Float)
}

/// Plays nothing (tests, previews and scripted captures).
@MainActor final class SilentCuePlayer: CuePlayer {
    func prepare(_ cue: UICue, url: URL) -> Bool { true }
    func play(_ cue: UICue, volume: Float) {}
}

/// `AVAudioPlayer`s prepared in advance (`prepareToPlay()`), on the system's default output.
@MainActor final class PreparedAudioPlayer: CuePlayer {
    private var players: [UICue: AVAudioPlayer] = [:]
    func prepare(_ cue: UICue, url: URL) -> Bool {
        guard let player = try? AVAudioPlayer(contentsOf: url) else { return false }
        player.prepareToPlay()
        players[cue] = player
        return true
    }
    func play(_ cue: UICue, volume: Float) {
        guard let player = players[cue] else { return }
        player.volume = volume
        player.currentTime = 0
        player.play()
    }
}

/// Interface sounds: few, meaningful cues (completion, failure, deliberate actions), never hovers,
/// clicks or progress ticks.
///
/// - "Play sound effects" (on by default) and the volume (0.6) live in `UserDefaults`.
/// - The system's "Play user interface sound effects" setting is respected: when it is off the app stays
///   silent unless the user turned sounds on explicitly in the app's settings.
/// - A cue never plays more than once per 80 ms, so bursts collapse.
/// - Scripted captures (`-NTSRecording YES`, or any `-NTSAppearance` launch used by the screenshot tour)
///   are silent.
/// - A missing sound file is a silent no-op.
@MainActor final class AppSounds {
    nonisolated static let enabledKey = "playSoundEffects"
    nonisolated static let explicitKey = "soundEffectsExplicitlyEnabled"
    nonisolated static let volumeKey = "soundEffectsVolume"
    nonisolated static let defaultVolume = 0.6
    nonisolated static let debounce: TimeInterval = 0.08
    nonisolated static let fileExtensions = ["caf", "wav"]

    private let player: CuePlayer
    private let defaults: UserDefaults
    private let now: () -> Date
    private let systemSoundsEnabled: () -> Bool
    private var lastPlayed: [UICue: Date] = [:]
    /// Cues whose files were found and prepared.
    private(set) var available: Set<UICue> = []
    /// True while the app records a clip or runs a scripted capture.
    var isSuppressed: Bool

    init(player: CuePlayer, soundsFolder: URL?, defaults: UserDefaults = .standard, now: @escaping () -> Date = Date.init,
         systemSoundsEnabled: @escaping () -> Bool = AppSounds.systemInterfaceSoundsEnabled, suppressed: Bool = false) {
        self.player = player; self.defaults = defaults; self.now = now
        self.systemSoundsEnabled = systemSoundsEnabled; isSuppressed = suppressed
        for cue in UICue.allCases {
            if let url = Self.file(for: cue, in: soundsFolder), player.prepare(cue, url: url) { available.insert(cue) }
        }
    }

    /// The app's sounds: bundled files, the real player, silent during scripted captures.
    static func live() -> AppSounds {
        let d = UserDefaults.standard
        let scripted = d.bool(forKey: "NTSRecording") || d.string(forKey: "NTSAppearance") != nil
        let folder = Bundle.main.resourceURL?.appending(path: "Sounds")
        return AppSounds(player: scripted ? SilentCuePlayer() : PreparedAudioPlayer(), soundsFolder: folder, suppressed: scripted)
    }

    /// A silent instance for previews and tests.
    static func silent() -> AppSounds { AppSounds(player: SilentCuePlayer(), soundsFolder: nil, suppressed: true) }

    /// The bundled file for a cue (`<cue>.caf`, else `<cue>.wav`), or nil when it is missing.
    nonisolated static func file(for cue: UICue, in folder: URL?) -> URL? {
        guard let folder else { return nil }
        return fileExtensions.lazy.map { folder.appending(path: "\(cue.rawValue).\($0)") }
            .first { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// The global "Play user interface sound effects" preference (on unless set to 0).
    nonisolated static func systemInterfaceSoundsEnabled() -> Bool {
        let value = CFPreferencesCopyValue("com.apple.sound.uiaudio.enabled" as CFString, kCFPreferencesAnyApplication,
                                           kCFPreferencesCurrentUser, kCFPreferencesAnyHost)
        return (value as? NSNumber)?.boolValue ?? true
    }

    var isEnabled: Bool { defaults.object(forKey: Self.enabledKey) as? Bool ?? true }
    var volume: Float { Float(defaults.object(forKey: Self.volumeKey) as? Double ?? Self.defaultVolume) }

    /// Whether a cue would sound now (setting, system preference, suppression; not the debounce).
    var wouldPlay: Bool {
        guard isEnabled, !isSuppressed else { return false }
        return systemSoundsEnabled() || defaults.bool(forKey: Self.explicitKey)
    }

    func play(_ cue: UICue) {
        guard wouldPlay, available.contains(cue) else { return }
        let t = now()
        if let last = lastPlayed[cue], t.timeIntervalSince(last) < Self.debounce { return }
        lastPlayed[cue] = t
        player.play(cue, volume: min(max(volume, 0), 1))
    }
}
