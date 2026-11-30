import Metal
import NeuralTextureKit
import SwiftUI

/// The Settings window: General, Sounds and Compute tabs.
struct SettingsView: View {
    var body: some View {
        TabView {
            Tab("General", systemImage: "gearshape") { GeneralSettings() }
            Tab("Sounds", systemImage: "speaker.wave.2") { SoundSettings() }
            Tab("Compute", systemImage: "cpu") { ComputeSettings() }
        }
        .frame(width: 460)
    }
}

private struct GeneralSettings: View {
    @AppStorage("NTSTrainingPanelExpanded") private var panelExpanded = true
    @AppStorage(StudioModel.reopenLastSessionKey) private var reopenLastSession = true

    var body: some View {
        Form {
            Section("Workspace") {
                Toggle("Expand the training panel", isOn: $panelExpanded)
                Toggle("Reopen last session at launch", isOn: $reopenLastSession)
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

/// "Play sound effects" and the volume. When the system's interface sounds are off the app stays
/// silent unless sounds are turned on here, which records the explicit choice.
struct SoundSettings: View {
    @AppStorage(AppSounds.enabledKey) private var enabled = true
    @AppStorage(AppSounds.explicitKey) private var explicit = false
    @AppStorage(AppSounds.volumeKey) private var volume = AppSounds.defaultVolume
    var systemSoundsOn = AppSounds.systemInterfaceSoundsEnabled()

    private var effective: Binding<Bool> {
        Binding(get: { enabled && (systemSoundsOn || explicit) }, set: { on in enabled = on; explicit = on })
    }

    var body: some View {
        Form {
            Section {
                Toggle("Play sound effects", isOn: effective)
                LabeledContent("Volume") {
                    HStack(spacing: Spacing.s) {
                        Image(systemName: "speaker.fill").foregroundStyle(.secondary).accessibilityHidden(true)
                        Slider(value: $volume, in: 0...1)
                            .accessibilityLabel("Sound effects volume")
                            .accessibilityValue(Text(volume, format: .percent.precision(.fractionLength(0))))
                        Image(systemName: "speaker.wave.3.fill").foregroundStyle(.secondary).accessibilityHidden(true)
                        Button("Reset", systemImage: "arrow.counterclockwise") { volume = AppSounds.defaultVolume }
                            .labelStyle(.iconOnly)
                            .buttonStyle(.borderless)
                            .disabled(volume == AppSounds.defaultVolume)
                            .help("Reset to \(Int(AppSounds.defaultVolume * 100))%")
                    }
                }
                .disabled(!effective.wrappedValue)
            } footer: {
                Text(systemSoundsOn
                     ? "Cues for imports, training, finished queues, exports and errors."
                     : "System interface sounds are off in Sound settings, so Neural Texture Studio stays silent unless you turn sounds on here.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct ComputeSettings: View {
    var body: some View {
        Form {
            Section {
                LabeledContent("GPU", value: MTLCreateSystemDefaultDevice()?.name ?? "Unavailable")
                LabeledContent("CPU cores") { Text(ProcessInfo.processInfo.activeProcessorCount, format: .number).monospacedDigit() }
            } footer: {
                Text("The GPU backend runs every training step on the GPU (Metal and Metal Performance Shaders Graph). The CPU backend uses Accelerate and is bit-for-bit reproducible for a given seed, whatever the core count.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}
