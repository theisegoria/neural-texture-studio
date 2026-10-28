import AppKit
import NeuralTextureKit
import Observation
import Synchronization
import SwiftUI

/// One material in the queue: its sources, settings, trained model and measurements.
@MainActor @Observable
final class MaterialDocument: Identifiable {
    enum State: Equatable { case loading, ready, queued, training, trained, failed(String) }

    let id = UUID()
    var name: String
    var folder: URL?
    var sources: [ChannelSource]
    var target: MaterialTarget?
    var mipChain: [MaterialTarget] = []
    var settings: TrainingSettings
    var length: TrainingLength = .standard
    var state: State = .loading
    var model: NeuralTextureModel?
    var modelURL: URL?
    /// Decoded mips of the current model (or the live snapshot while training).
    var decoded: [[Float]] = []
    var report: QualityReport?
    var baselines: [BlockCompressionBaseline.Codec: BlockCompressionBaseline] = [:]
    var measuringBaselines = false
    var history: [TrainingSample] = []
    var progress: TrainingProgress?
    var trainingDevice: String?
    var trainingSeconds: Double?
    var isDemo = false
    /// True when a reopened project's source folder or maps no longer exist: the model still loads.
    var sourcesMissing = false
    /// Settings restored from a project, applied by `load(_:)` instead of defaults for the loaded size.
    var pendingSettings: TrainingSettings?
    /// Bumps whenever `decoded` changes so image caches refresh.
    var decodeGeneration = 0

    init(name: String, folder: URL?, sources: [ChannelSource]) {
        self.name = name; self.folder = folder; self.sources = sources
        settings = TrainingSettings()
    }

    var assignedRoles: [ChannelRole] { Array(Set(sources.flatMap(\.roles))).sorted() }
    var size: Int { target?.size ?? 0 }
}

enum ViewMode: String, CaseIterable, Identifiable {
    case sideBySide, wipe, difference, source, neural, lit
    var id: String { rawValue }
    var title: String {
        switch self {
        case .sideBySide: "Side by Side"
        case .wipe: "Wipe"
        case .difference: "Difference"
        case .source: "Source"
        case .neural: "Neural"
        case .lit: "Lit Preview"
        }
    }
    var symbol: String {
        switch self {
        case .sideBySide: "rectangle.split.2x1"
        case .wipe: "slider.horizontal.below.rectangle"
        case .difference: "plusminus"
        case .source: "photo"
        case .neural: "brain"
        case .lit: "light.max"
        }
    }
}

/// Shared flag the training thread polls.
final class StopFlag: Sendable {
    private let value = Atomic<Bool>(false)
    func stop() { value.store(true, ordering: .relaxed) }
    var isSet: Bool { value.load(ordering: .relaxed) }
}

@MainActor @Observable
final class StudioModel {
    var documents: [MaterialDocument] = []
    var selection: MaterialDocument.ID?
    var errorMessage: String?
    var pendingImport: PendingImport?
    var viewMode: ViewMode = .sideBySide
    var channel: ChannelRole = .albedo
    var mip = 0
    var differenceGain: Double = 8
    var showInspector = true
    var trainingID: MaterialDocument.ID?
    var queue: [MaterialDocument.ID] = []
    private var stopFlag: StopFlag?

    // Project (see ProjectSession.swift).
    var projectURL: URL?
    /// Bumped on structural edits (materials added or closed, sources reassigned, models trained).
    var editCount = 0
    var savedEditCount = 0
    /// `project.json` as last saved or opened; settings edits are detected by comparing against it.
    var savedProject: ProjectFile?
    var recentProjects: [URL] = (UserDefaults.standard.stringArray(forKey: "NTSRecentProjects") ?? []).map { URL(filePath: $0) }

    var current: MaterialDocument? { documents.first { $0.id == selection } }
    var isTraining: Bool { trainingID != nil }

    func select(_ id: MaterialDocument.ID?) {
        selection = id
        if let doc = current {
            if !doc.assignedRoles.contains(channel), let first = doc.assignedRoles.first { channel = first }
            mip = min(mip, max(0, NeuralTextureModel.mipCount(forSize: max(doc.size, 16)) - 1))
        }
    }

    func stepChannel(_ delta: Int) {
        guard let roles = current?.assignedRoles, !roles.isEmpty else { return }
        let i = roles.firstIndex(of: channel) ?? 0
        channel = roles[(i + delta + roles.count) % roles.count]
    }

    // MARK: Opening

    struct PendingImport: Identifiable {
        let id = UUID()
        var folder: URL
        var sources: [ChannelSource]
    }

    func open(_ url: URL) {
        if url.pathExtension.lowercased() == ProjectFile.fileExtension { openProject(url); return }
        if url.pathExtension.lowercased() == NTEXFormat.fileExtension { openModel(url); return }
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue {
            beginImport(folder: url)
        } else if ChannelDetection.imageExtensions.contains(url.pathExtension.lowercased()) {
            beginImport(folder: url.deletingLastPathComponent())
        }
    }

    func beginImport(folder: URL) {
        do {
            let sources = try ChannelDetection.scan(folder: folder)
            guard !sources.isEmpty else { errorMessage = "\(folder.lastPathComponent) has no images."; return }
            pendingImport = PendingImport(folder: folder, sources: sources)
        } catch { errorMessage = error.localizedDescription }
    }

    func finishImport(_ pending: PendingImport, name: String) {
        let doc = MaterialDocument(name: name, folder: pending.folder, sources: pending.sources)
        add(doc)
        load(doc)
    }

    func addDemo() {
        if let existing = documents.first(where: { $0.isDemo }) { select(existing.id); return }
        guard let folder = StudioResources.demoFolder else { errorMessage = "The demo material is missing from the app."; return }
        let sources = (try? ChannelDetection.scan(folder: folder)) ?? []
        let doc = MaterialDocument(name: DemoMaterial.name, folder: folder, sources: sources)
        doc.isDemo = true
        doc.length = .standard
        add(doc)
        load(doc)
        if let url = StudioResources.demoModel, let model = try? NTEXFormat.read(url) {
            doc.model = model
            doc.settings.density = model.density ?? .quality
            doc.state = .trained
        }
    }

    private func add(_ doc: MaterialDocument) {
        documents.append(doc)
        editCount += 1
        select(doc.id)
    }

    func openModel(_ url: URL) {
        do {
            let model = try NTEXFormat.read(url)
            // A model next to its material folder (same name) picks the folder up for comparisons.
            let folder = url.deletingPathExtension()
            let sources = (try? ChannelDetection.scan(folder: folder)) ?? []
            let doc = MaterialDocument(name: model.name, folder: sources.isEmpty ? nil : folder, sources: sources)
            doc.model = model; doc.modelURL = url
            doc.settings.density = model.density ?? .quality
            doc.settings.hiddenWidth = model.hiddenWidth
            add(doc)
            doc.state = .trained
            if sources.isEmpty { decode(doc) } else { load(doc) }
        } catch { errorMessage = error.localizedDescription }
    }

    /// Reads and encodes the sources off the main thread.
    func load(_ doc: MaterialDocument) {
        let wasTrained = doc.model != nil
        doc.state = .loading
        let name = doc.name, sources = doc.sources
        Task.detached(priority: .userInitiated) {
            do {
                let target = try MaterialImporter.makeTarget(name: name, sources: sources)
                let chain = target.mipChain()
                await MainActor.run {
                    doc.target = target; doc.mipChain = chain
                    doc.settings = doc.pendingSettings
                        ?? TrainingSettings(density: doc.settings.density, quality: doc.length, size: target.size, backend: doc.settings.backend)
                    doc.pendingSettings = nil
                    doc.sourcesMissing = false
                    doc.state = wasTrained || doc.model != nil ? .trained : .ready
                    if self.selection == doc.id { self.select(doc.id) }
                    if doc.model != nil { self.decode(doc) }
                    self.measureBaselines(doc)
                }
            } catch {
                await MainActor.run { doc.state = .failed(error.localizedDescription) }
            }
        }
    }

    func reassign(_ doc: MaterialDocument, source: URL, to role: ChannelRole?) {
        guard let i = doc.sources.firstIndex(where: { $0.url == source }) else { return }
        if let role { for j in doc.sources.indices where doc.sources[j].role == role { doc.sources[j].role = nil } }
        doc.sources[i].role = role
        resetAfterSourceChange(doc)
    }

    func setFlipGreen(_ doc: MaterialDocument, source: URL, _ flip: Bool) {
        guard let i = doc.sources.firstIndex(where: { $0.url == source }) else { return }
        doc.sources[i].flipGreen = flip
        resetAfterSourceChange(doc)
    }

    private func resetAfterSourceChange(_ doc: MaterialDocument) {
        doc.model = nil; doc.decoded = []; doc.report = nil; doc.baselines = [:]; doc.history = []
        doc.decodeGeneration += 1
        editCount += 1
        load(doc)
    }

    func close(_ id: MaterialDocument.ID) {
        if trainingID == id { stopTraining() }
        queue.removeAll { $0 == id }
        if documents.contains(where: { $0.id == id }) { editCount += 1 }
        documents.removeAll { $0.id == id }
        if selection == id { select(documents.last?.id) }
    }

    // MARK: Measurements

    func decode(_ doc: MaterialDocument) {
        guard let model = doc.model else { return }
        Task.detached(priority: .userInitiated) {
            let decoded = Self.decodeAll(model)
            await MainActor.run {
                // A retrain may have started while this decode ran; its live snapshots own the view now.
                guard doc.state != .training, doc.model.map({ $0.layout == model.layout && $0.size == model.size }) ?? false else { return }
                doc.decoded = decoded
                doc.decodeGeneration += 1
                if !doc.mipChain.isEmpty, doc.mipChain[0].layout == model.layout, doc.mipChain[0].size == model.size {
                    doc.report = QualityReport.measure(decoded: decoded, against: doc.mipChain)
                }
            }
        }
    }

    nonisolated static func decodeAll(_ model: NeuralTextureModel) -> [[Float]] {
        if let gpu = try? GPUDecoder(), let decoded = try? gpu.decodeAll(model) { return decoded }
        return (0..<model.mips).map { model.decodeMip($0) }
    }

    func measureBaselines(_ doc: MaterialDocument) {
        guard let target = doc.target, doc.baselines.isEmpty, !doc.measuringBaselines else { return }
        doc.measuringBaselines = true
        Task.detached(priority: .utility) {
            var results: [BlockCompressionBaseline.Codec: BlockCompressionBaseline] = [:]
            for codec in BlockCompressionBaseline.Codec.allCases {
                if let b = try? BlockCompressionBaseline.measure(target, codec: codec) { results[codec] = b }
            }
            await MainActor.run { doc.baselines = results; doc.measuringBaselines = false }
        }
    }

    // MARK: Training

    func setLength(_ doc: MaterialDocument, _ length: TrainingLength) {
        doc.length = length
        editCount += 1
        if doc.size > 0 { doc.settings.steps = length.steps(size: doc.size, batch: doc.settings.batch) }
    }

    func setBackend(_ doc: MaterialDocument, _ backend: TrainingBackend) {
        doc.settings.backend = backend
        editCount += 1
        doc.settings.batch = backend.resolved == .gpu ? 32768 : 8192
        if doc.size > 0 { doc.settings.steps = doc.length.steps(size: doc.size, batch: doc.settings.batch) }
    }

    func startTraining(_ doc: MaterialDocument? = nil) {
        guard let doc = doc ?? current else { return }
        if isTraining {
            if trainingID != doc.id, !queue.contains(doc.id) { queue.append(doc.id); doc.state = .queued }
            return
        }
        guard let target = doc.target else { errorMessage = "The material is still loading."; return }
        let settings = doc.settings
        let flag = StopFlag()
        stopFlag = flag
        trainingID = doc.id
        doc.state = .training
        doc.history = []
        doc.progress = nil
        doc.model = nil
        doc.report = nil
        editCount += 1
        let chain = doc.mipChain
        Task.detached(priority: .userInitiated) {
            do {
                let trainer = try NeuralTextureTrainer(target: target, settings: settings)
                let device = trainer.backendName
                await MainActor.run { doc.trainingDevice = device }
                var lastSnapshot = Date()
                var lastUI = Date.distantPast
                let model = try trainer.train(reportEvery: 10) { p in
                    if flag.isSet { return .stop }
                    let now = Date()
                    var psnr: Double?
                    var rolePSNR: [ChannelRole: Double] = [:]
                    var snapshot: [[Float]]?
                    // A decoded snapshot every few seconds: live preview and PSNR on the real quantized model.
                    if now.timeIntervalSince(lastSnapshot) > 3 || p.step == p.steps {
                        lastSnapshot = now
                        let model = trainer.makeModel()
                        let decoded = Self.decodeAll(model)
                        // Mip 0 only, from the snapshot already decoded: one pass gives the mean and every role.
                        let report = QualityReport.measure(decoded: [decoded[0]], against: [chain[0]])
                        psnr = report.meanPSNR()
                        for role in report.roles { if let e = report.error(role) { rolePSNR[role] = e.psnr } }
                        snapshot = decoded
                    }
                    if psnr != nil || now.timeIntervalSince(lastUI) > 0.1 {
                        lastUI = now
                        let sample = TrainingSample(step: p.step, loss: p.loss, psnr: psnr, rolePSNR: rolePSNR)
                        Task { @MainActor in
                            doc.progress = p
                            doc.history.append(sample)
                            if let snapshot { doc.decoded = snapshot; doc.decodeGeneration += 1 }
                        }
                    }
                    return .proceed
                }
                await MainActor.run { self.finishTraining(doc, model: model, seconds: doc.progress?.elapsed) }
            } catch {
                await MainActor.run {
                    doc.state = .failed(error.localizedDescription)
                    self.errorMessage = error.localizedDescription
                    self.trainingID = nil
                    self.startNextQueued()
                }
            }
        }
    }

    private func finishTraining(_ doc: MaterialDocument, model: NeuralTextureModel, seconds: Double?) {
        doc.model = model
        doc.trainingSeconds = seconds
        doc.state = .trained
        doc.modelURL = nil
        if documents.contains(where: { $0 === doc }) { editCount += 1 }
        trainingID = nil
        stopFlag = nil
        decode(doc)
        startNextQueued()
    }

    func stopTraining() {
        stopFlag?.stop()
        queue.removeAll()
        for doc in documents where doc.state == .queued { doc.state = doc.model == nil ? .ready : .trained }
    }

    /// Queues every material without a model (or all selected ones) and starts the first.
    func trainAll() {
        for doc in documents where doc.model == nil && doc.target != nil && doc.id != trainingID && !queue.contains(doc.id) {
            queue.append(doc.id); doc.state = .queued
        }
        if !isTraining { startNextQueued() }
    }

    private func startNextQueued() {
        while let next = queue.first {
            queue.removeFirst()
            if let doc = documents.first(where: { $0.id == next }) { startTraining(doc); return }
        }
    }

    // MARK: Export

    func exportModel(_ doc: MaterialDocument, to url: URL) {
        guard let model = doc.model else { return }
        do { try NTEXFormat.write(model, to: url); doc.modelURL = url } catch { errorMessage = error.localizedDescription }
    }

    func exportDecoder(to folder: URL) {
        do { try ReferenceDecoder.export(to: folder); NSWorkspace.shared.activateFileViewerSelecting([folder]) }
        catch { errorMessage = error.localizedDescription }
    }

    func exportDecodedPNGs(_ doc: MaterialDocument, to folder: URL) {
        guard let model = doc.model, !doc.decoded.isEmpty else { return }
        let decoded = doc.decoded[0]
        Task.detached(priority: .userInitiated) {
            do {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                for role in model.layout.roles {
                    try TextureImage.writePNG(rgba: model.decodedRGBA(mip: 0, role: role, decoded: decoded), width: model.size, height: model.size,
                                              to: folder.appending(path: "\(model.name)_\(role.rawValue).png"),
                                              bitDepth: role == .height ? 16 : 8, channels: role.components == 1 ? 1 : 3)
                }
                await MainActor.run { NSWorkspace.shared.activateFileViewerSelecting([folder]) }
            } catch { await MainActor.run { self.errorMessage = error.localizedDescription } }
        }
    }
}

enum StudioResources {
    static var demoFolder: URL? { Bundle.main.url(forResource: "WornPanels", withExtension: nil) }
    static var demoModel: URL? { Bundle.main.url(forResource: "WornPanels", withExtension: NTEXFormat.fileExtension) }
}
