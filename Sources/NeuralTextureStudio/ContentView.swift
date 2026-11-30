import AppKit
import NeuralTextureKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(StudioModel.self) private var studio
    @State private var dropTargeted = false

    var body: some View {
        @Bindable var studio = studio
        NavigationSplitView {
            Sidebar()
                .navigationSplitViewColumnWidth(min: 230, ideal: 270, max: 340)
        } detail: {
            if let doc = studio.current { Workspace(document: doc).id(doc.id) } else { WelcomeView() }
        }
        .sheet(item: $studio.pendingImport) { pending in ImportSheet(pending: pending) }
        .alert("Neural Texture Studio", isPresented: Binding(get: { studio.errorMessage != nil }, set: { if !$0 { studio.errorMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(studio.errorMessage ?? "") }
        .dropDestination(for: URL.self) { urls, _ in
            urls.forEach(studio.open)
            return !urls.isEmpty
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .strokeBorder(.tint, style: StrokeStyle(lineWidth: 3, dash: [10, 7]))
                    .padding(10)
                    .allowsHitTesting(false)
            }
        }
        .onOpenURL { studio.open($0) }
        .background { ProjectEditedTracker() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in studio.autosaveSession() }
        .task {
            LaunchOptions.apply(to: studio)
            studio.reopenLastSessionIfWanted()
        }
    }
}

/// Scriptable launch for demos, screenshots and UI tests, for example
///   open "Neural Texture Studio.app" --args -NTSDemoOnLaunch YES -NTSTrainOnLaunch YES
enum LaunchOptions {
    @MainActor static func apply(to studio: StudioModel) {
        let d = UserDefaults.standard
        switch d.string(forKey: "NTSAppearance") {
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        default: break
        }
        guard studio.documents.isEmpty else { return }
        if d.bool(forKey: "NTSDemoOnLaunch") { studio.addDemo() }
        if let folder = d.string(forKey: "NTSOpenFolder") {
            let url = URL(filePath: (folder as NSString).expandingTildeInPath)
            if let sources = try? ChannelDetection.scan(folder: url) {
                studio.finishImport(.init(folder: url, sources: sources), name: url.lastPathComponent)
            }
        }
        // Several material folders (separated by ";") for the batch queue, optionally all queued for training.
        for folder in (d.string(forKey: "NTSQueueFolders") ?? "").split(separator: ";").map(String.init) where !folder.isEmpty {
            let url = URL(filePath: (folder as NSString).expandingTildeInPath)
            if let sources = try? ChannelDetection.scan(folder: url) {
                studio.finishImport(.init(folder: url, sources: sources), name: url.lastPathComponent)
            }
        }
        if let folder = d.string(forKey: "NTSImportFolder") {
            studio.beginImport(folder: URL(filePath: (folder as NSString).expandingTildeInPath))
        }
        if d.bool(forKey: "NTSTrainAll") {
            Task { @MainActor in
                while studio.documents.contains(where: { $0.target == nil && $0.state == .loading }) { try? await Task.sleep(for: .milliseconds(100)) }
                if let backend = d.string(forKey: "NTSBackend").flatMap(TrainingBackend.init(rawValue:)) {
                    for doc in studio.documents { studio.setBackend(doc, backend) }
                }
                if let length = d.string(forKey: "NTSLength").flatMap(TrainingLength.init(rawValue:)) {
                    for doc in studio.documents { studio.setLength(doc, length) }
                }
                for doc in studio.documents where doc.isDemo { doc.model = nil }
                studio.trainAll()
            }
        }
        if let mode = d.string(forKey: "NTSViewMode").flatMap(ViewMode.init(rawValue:)) { studio.viewMode = mode }
        if let role = d.string(forKey: "NTSChannel").flatMap(ChannelRole.init(rawValue:)) { studio.channel = role }
        if d.object(forKey: "NTSInspector") != nil { studio.showInspector = d.bool(forKey: "NTSInspector") }
        guard let doc = studio.current else { return }
        if let length = d.string(forKey: "NTSLength").flatMap(TrainingLength.init(rawValue:)) { studio.setLength(doc, length) }
        if d.bool(forKey: "NTSTrainOnLaunch") {
            // Wait for the sources to load, then train from scratch.
            Task { @MainActor in
                while doc.target == nil, doc.state == .loading || doc.state == .trained { try? await Task.sleep(for: .milliseconds(100)) }
                if let backend = d.string(forKey: "NTSBackend").flatMap(TrainingBackend.init(rawValue:)) { studio.setBackend(doc, backend) }
                if let length = d.string(forKey: "NTSLength").flatMap(TrainingLength.init(rawValue:)) { studio.setLength(doc, length) }
                if d.object(forKey: "NTSSteps") != nil { doc.settings.steps = d.integer(forKey: "NTSSteps") }
                doc.model = nil
                studio.startTraining(doc)
            }
        }
    }
}
