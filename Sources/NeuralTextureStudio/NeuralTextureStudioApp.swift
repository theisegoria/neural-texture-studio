import AppKit
import Metal
import NeuralTextureKit
import SwiftUI

@main
struct NeuralTextureStudioApp: App {
    @State private var studio = StudioModel()

    var body: some Scene {
        Window("Neural Texture Studio", id: "main") {
            ContentView()
                .environment(studio)
                .frame(minWidth: 1100, minHeight: 720)
        }
        .defaultSize(width: 1500, height: 940)
        .commands { StudioCommands(studio: studio) }

        Settings {
            SettingsView()
        }
    }
}

struct StudioCommands: Commands {
    let studio: StudioModel

    var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Neural Texture Studio") { About.show() }
        }
        CommandGroup(replacing: .newItem) {
            Button("New Project") { studio.newProject() }.keyboardShortcut("n")
            Button("Open…") { ProjectPanels.open(studio) }.keyboardShortcut("o")
            Menu("Open Recent") {
                ForEach(studio.recentProjects, id: \.self) { url in
                    Button(url.deletingPathExtension().lastPathComponent) { studio.open(url) }
                }
                if !studio.recentProjects.isEmpty { Divider() }
                Button("Clear Menu") { studio.clearRecentProjects() }.disabled(studio.recentProjects.isEmpty)
            }
            Divider()
            Button("Import Material…") { OpenPanels.importFolder(studio) }.keyboardShortcut("i")
            Button("Open Neural Texture…") { OpenPanels.openModel(studio) }
            Divider()
            Button("Demo Material") { studio.addDemo() }.keyboardShortcut("n", modifiers: [.command, .shift])
        }
        CommandGroup(replacing: .saveItem) {
            Button("Save") { studio.saveProject() }.keyboardShortcut("s").disabled(studio.documents.isEmpty)
            Button("Save As…") { studio.saveProjectAs() }.keyboardShortcut("s", modifiers: [.command, .shift]).disabled(studio.documents.isEmpty)
            Divider()
            Button("Export Neural Texture…") { if let doc = studio.current { ExportPanels.model(studio, doc) } }
                .keyboardShortcut("e").disabled(studio.current?.model == nil)
            Button("Export Reference Decoder…") { ExportPanels.decoder(studio) }
            Divider()
            Button("Close Material") { if let id = studio.selection { studio.close(id) } }.keyboardShortcut("w").disabled(studio.current == nil)
        }
        CommandMenu("Training") {
            Button("Train") { studio.startTraining() }.keyboardShortcut("r").disabled(studio.current?.target == nil)
            Button("Train All Untrained") { studio.trainAll() }.keyboardShortcut("r", modifiers: [.command, .shift])
            Button("Stop Training") { studio.stopTraining() }.keyboardShortcut(".").disabled(!studio.isTraining)
        }
        CommandGroup(after: .toolbar) {
            Button(studio.showInspector ? "Hide Inspector" : "Show Inspector") { studio.showInspector.toggle() }
                .keyboardShortcut("i", modifiers: [.command, .option])
            Divider()
            Button("Next Channel") { studio.stepChannel(1) }.keyboardShortcut(.downArrow, modifiers: [.command, .option])
            Button("Previous Channel") { studio.stepChannel(-1) }.keyboardShortcut(.upArrow, modifiers: [.command, .option])
            Divider()
            ForEach(Array(ViewMode.allCases.enumerated()), id: \.element) { index, mode in
                Button(mode.title) { studio.viewMode = mode }.keyboardShortcut(KeyEquivalent(Character("\(index + 1)")))
            }
            Divider()
        }
    }
}

enum About {
    @MainActor static func show() {
        let credits = NSMutableAttributedString()
        let body: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11), .foregroundColor: NSColor.secondaryLabelColor]
        credits.append(NSAttributedString(string: "Random-access neural compression for PBR material sets, trained on Apple silicon.\n\n", attributes: body))
        credits.append(NSAttributedString(string: "Based on Random-Access Neural Compression of Material Textures (Vaidyanathan, Salvi, Wronski, Akenine-Möller, Ebelin & Lefohn, SIGGRAPH 2023).\n\n", attributes: body))
        credits.append(NSAttributedString(string: "Apache License 2.0.", attributes: body))
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
        NSApp.activate()
    }
}

struct SettingsView: View {
    @AppStorage("NTSTrainingPanelExpanded") private var panelExpanded = true
    @AppStorage(StudioModel.reopenLastSessionKey) private var reopenLastSession = true

    var body: some View {
        Form {
            Section("Workspace") {
                Toggle("Expand the training panel", isOn: $panelExpanded)
                Toggle("Reopen last session at launch", isOn: $reopenLastSession)
            }
            Section {
                LabeledContent("GPU", value: MTLCreateSystemDefaultDevice()?.name ?? "Unavailable")
                LabeledContent("CPU cores", value: "\(ProcessInfo.processInfo.activeProcessorCount)")
            } footer: {
                Text("The GPU backend runs the network with Metal Performance Shaders Graph; latent updates run on the CPU. The CPU backend uses Accelerate and is bit-for-bit reproducible for a given seed.")
            }
        }
        .formStyle(.grouped)
        .frame(width: 440)
        .fixedSize(horizontal: false, vertical: true)
    }
}
