import Foundation
@testable import NeuralTextureStudio
import Testing

/// Records what would have played; never touches an audio device.
@MainActor final class RecordingCuePlayer: CuePlayer {
    var prepared: [UICue] = []
    var played: [(UICue, Float)] = []
    func prepare(_ cue: UICue, url: URL) -> Bool { prepared.append(cue); return true }
    func play(_ cue: UICue, volume: Float) { played.append((cue, volume)) }
}

@MainActor @Suite struct AppSoundsTests {
    /// A folder with every cue as an (empty) file, alternating .caf and .wav.
    private func soundsFolder(missing: Set<UICue> = []) throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appending(path: "AppSoundsTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for (i, cue) in UICue.allCases.enumerated() where !missing.contains(cue) {
            try Data().write(to: folder.appending(path: "\(cue.rawValue).\(i % 2 == 0 ? "caf" : "wav")"))
        }
        return folder
    }
    private func defaults() -> UserDefaults { UserDefaults(suiteName: "AppSoundsTests-\(UUID().uuidString)")! }

    @Test func everyCueResolvesToAFileOrIsReportedMissing() throws {
        let folder = try soundsFolder(missing: [.error])
        for cue in UICue.allCases {
            let url = AppSounds.file(for: cue, in: folder)
            #expect((url == nil) == (cue == .error), "\(cue)")
            if let url { #expect(url.deletingPathExtension().lastPathComponent == cue.rawValue) }
        }
        let player = RecordingCuePlayer()
        let sounds = AppSounds(player: player, soundsFolder: folder, defaults: defaults(), systemSoundsEnabled: { true })
        #expect(sounds.available == Set(UICue.allCases).subtracting([.error]))
        sounds.play(.error)                       // missing file: a silent no-op
        #expect(player.played.isEmpty)
        // The repository's own Resources/Sounds: list what is still missing (the files are added later).
        let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let missing = UICue.allCases.filter { AppSounds.file(for: $0, in: repo.appending(path: "Resources/Sounds")) == nil }
        print("Resources/Sounds missing cues: \(missing.map(\.rawValue))")
    }

    @Test func burstsAreDebouncedPerCue() throws {
        var clock = Date(timeIntervalSinceReferenceDate: 1000)
        let player = RecordingCuePlayer()
        let sounds = AppSounds(player: player, soundsFolder: try soundsFolder(), defaults: defaults(), now: { clock }, systemSoundsEnabled: { true })
        sounds.play(.exportComplete)
        clock += 0.05; sounds.play(.exportComplete)        // within 80 ms: dropped
        sounds.play(.error)                                // another cue is independent
        clock += 0.04; sounds.play(.exportComplete)        // 90 ms after the first: plays
        #expect(player.played.map(\.0) == [.exportComplete, .error, .exportComplete])
    }

    @Test func theSettingAndVolumeGatePlayback() throws {
        let player = RecordingCuePlayer(), store = defaults()
        let sounds = AppSounds(player: player, soundsFolder: try soundsFolder(), defaults: store, systemSoundsEnabled: { true })
        store.set(false, forKey: AppSounds.enabledKey)
        sounds.play(.import)
        #expect(player.played.isEmpty)
        store.set(true, forKey: AppSounds.enabledKey); store.set(0.25, forKey: AppSounds.volumeKey)
        sounds.play(.import)
        #expect(player.played.count == 1 && player.played[0].1 == 0.25)
    }

    @Test func systemPreferenceOffIsSilentUnlessExplicitlyEnabled() throws {
        let player = RecordingCuePlayer(), store = defaults()
        let sounds = AppSounds(player: player, soundsFolder: try soundsFolder(), defaults: store, systemSoundsEnabled: { false })
        sounds.play(.trainingComplete)
        #expect(player.played.isEmpty)
        store.set(true, forKey: AppSounds.explicitKey)
        sounds.play(.trainingComplete)
        #expect(player.played.map(\.0) == [.trainingComplete])
    }

    @Test func scriptedCapturesAreSilent() throws {
        let player = RecordingCuePlayer()
        let sounds = AppSounds(player: player, soundsFolder: try soundsFolder(), defaults: defaults(), systemSoundsEnabled: { true }, suppressed: true)
        for cue in UICue.allCases { sounds.play(cue) }
        #expect(player.played.isEmpty)
        sounds.isSuppressed = false
        sounds.play(.queueComplete)
        #expect(player.played.count == 1)
    }

    @Test func aBatchEndsWithOneQueueCompleteCue() {
        // Items finishing while the queue continues are silent; the last plays queueComplete once.
        #expect(StudioModel.completionCue(queueEmpty: false, batchActive: true) == nil)
        #expect(StudioModel.completionCue(queueEmpty: true, batchActive: true) == .queueComplete)
        #expect(StudioModel.completionCue(queueEmpty: true, batchActive: false) == .trainingComplete)
    }
}
