import AppKit
import Foundation
@testable import NeuralTextureKit
@testable import NeuralTextureStudio
import SwiftUI
import Testing

/// Offscreen renders of the key screens to `build/screens/*.png` (light and dark, default and minimum
/// window size), for review without opening a window. Opt-in: `NTS_RENDER_SCREENS=1`.
@MainActor @Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["NTS_RENDER_SCREENS"] != nil))
struct ScreenRenderTests {
    static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static let output = repo.appending(path: "build/screens")
    static let sizes: [(name: String, size: CGSize)] = [("default", CGSize(width: 1360, height: 840)), ("minimum", CGSize(width: 1100, height: 720))]

    /// Renders `view` into a PNG through an NSHostingView in a window that is never ordered on screen
    /// (so AppKit-backed controls, lists and backgrounds draw), after letting async image work settle.
    static func render<V: View>(_ view: V, size: CGSize, dark: Bool, name: String) throws {
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)!
        let host = NSHostingView(rootView: view.background(Color(nsColor: .windowBackgroundColor)))
        let window = NSWindow(contentRect: CGRect(origin: .zero, size: size), styleMask: [.titled, .fullSizeContentView],
                              backing: .buffered, defer: true)
        window.isReleasedWhenClosed = false
        window.appearance = appearance
        window.contentView = host
        defer { window.contentView = nil; window.close() }
        host.frame = CGRect(origin: .zero, size: size)
        for _ in 0..<12 {
            host.layoutSubtreeIfNeeded()
            RunLoop.main.run(until: Date(timeIntervalSinceNow: 0.1))
        }
        var image: NSBitmapImageRep?
        appearance.performAsCurrentDrawingAppearance {
            host.layoutSubtreeIfNeeded()
            if let rep = host.bitmapImageRepForCachingDisplay(in: host.bounds) {
                host.cacheDisplay(in: host.bounds, to: rep)
                image = rep
            }
        }
        guard let png = image?.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        try png.write(to: output.appending(path: "\(name)-\(dark ? "dark" : "light").png"))
    }

    /// A studio holding the WornPanels sample, trained (the bundled .ntex) and measured.
    static func trainedStudio() throws -> (StudioModel, MaterialDocument) {
        let studio = StudioModel(sounds: .silent())
        let folder = repo.appending(path: "Sources/NeuralTextureStudio/Resources/WornPanels")
        let doc = MaterialDocument(name: "WornPanels", folder: folder, sources: try ChannelDetection.scan(folder: folder))
        let model = try NTEXFormat.read(repo.appending(path: "Sources/NeuralTextureStudio/Resources/WornPanels.ntex"))
        let target = try MaterialImporter.makeTarget(name: "WornPanels", sources: doc.sources, sizeLimit: model.size)
        doc.target = target; doc.mipChain = target.mipChain(); doc.model = model
        doc.decoded = (0..<model.mips).map(model.decodeMip)
        doc.report = QualityReport.measure(decoded: doc.decoded, against: doc.mipChain)
        doc.state = .trained; doc.trainingSeconds = 41; doc.trainingDevice = "GPU"
        doc.history = stride(from: 100, through: 6000, by: 100).map { step in
            let t = Double(step) / 6000
            return TrainingSample(step: step, loss: 0.02 * exp(-4 * t) + 0.0008, psnr: step % 500 == 0 ? 22 + 12 * (1 - exp(-4 * t)) : nil, rolePSNR: [:])
        }
        doc.blockExportSummary = "BC5 · 14.1 bits per texel · 35.3 dB"
        studio.documents = [doc]
        studio.selection = doc.id
        return (studio, doc)
    }

    @Test func welcome() throws {
        let studio = StudioModel(sounds: .silent())
        for (name, size) in Self.sizes { for dark in [false, true] {
            try Self.render(ContentView().environment(studio).tint(Palette.accent), size: size, dark: dark, name: "welcome-\(name)")
        } }
    }

    @Test func workspace() throws {
        let (studio, _) = try Self.trainedStudio()
        for (name, size) in Self.sizes { for dark in [false, true] {
            try Self.render(ContentView().environment(studio).tint(Palette.accent), size: size, dark: dark, name: "workspace-\(name)")
        } }
    }

    @Test func inspector() throws {
        let (studio, doc) = try Self.trainedStudio()
        for dark in [false, true] {
            try Self.render(InspectorView(document: doc).environment(studio).tint(Palette.accent).frame(width: 340, height: 1500),
                            size: CGSize(width: 340, height: 1500), dark: dark, name: "inspector")
        }
    }

    /// The training-memory estimate for an 8192² nine-role material (paged) and the 256² sample.
    @Test func trainingMemory() throws {
        let gpu = TrainingSettings(density: .quality, quality: .standard, size: 8192, backend: .gpu)
        let rows = Form {
            Section("8192² · nine roles") {
                TrainingMemoryRow(plan: TrainingMemoryPlan(size: 8192, outputs: 17, settings: gpu), sharing: false, shareMipPairs: {})
            }
            Section("256² · nine roles") {
                TrainingMemoryRow(plan: TrainingMemoryPlan(size: 256, outputs: 17, settings: TrainingSettings()), sharing: false, shareMipPairs: {})
            }
        }.formStyle(.grouped)
        for dark in [false, true] {
            try Self.render(rows.tint(Palette.accent).frame(width: 340, height: 260), size: CGSize(width: 340, height: 260), dark: dark, name: "training-memory")
        }
    }

    @Test func settings() throws {
        for dark in [false, true] {
            try Self.render(SoundSettings(systemSoundsOn: false).tint(Palette.accent).frame(width: 460, height: 240),
                            size: CGSize(width: 460, height: 240), dark: dark, name: "settings-sounds")
        }
    }
}
