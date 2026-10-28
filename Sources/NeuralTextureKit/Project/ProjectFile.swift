import Foundation

/// One point of a training run: the loss every few steps and, at decoded snapshots, the mean and
/// per-role PSNR of mip 0.
public struct TrainingSample: Identifiable, Hashable, Codable, Sendable {
    public var step: Int
    public var loss: Double
    public var psnr: Double?
    public var rolePSNR: [ChannelRole: Double]
    public var id: Int { step }

    public init(step: Int, loss: Double, psnr: Double? = nil, rolePSNR: [ChannelRole: Double] = [:]) {
        self.step = step; self.loss = loss; self.psnr = psnr; self.rolePSNR = rolePSNR
    }

    private enum CodingKeys: String, CodingKey { case step, loss, psnr, rolePSNR }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        step = try c.decode(Int.self, forKey: .step)
        loss = try c.decode(Double.self, forKey: .loss)
        psnr = try c.decodeIfPresent(Double.self, forKey: .psnr)
        let raw = try c.decodeIfPresent([String: Double].self, forKey: .rolePSNR) ?? [:]
        rolePSNR = Dictionary(uniqueKeysWithValues: raw.compactMap { k, v in ChannelRole(rawValue: k).map { ($0, v) } })
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(step, forKey: .step)
        try c.encode(loss, forKey: .loss)
        try c.encodeIfPresent(psnr, forKey: .psnr)
        if !rolePSNR.isEmpty {
            try c.encode(Dictionary(uniqueKeysWithValues: rolePSNR.map { ($0.key.rawValue, $0.value) }), forKey: .rolePSNR)
        }
    }
}

/// `project.json` of an `.ntexproject` package: the material queue, its settings and the view state.
/// Trained models live beside it in `models/<n>.ntex` and training histories in `history/<n>.json`,
/// where `n` is the material's index in `materials`.
public struct ProjectFile: Codable, Sendable, Equatable {
    public static let fileExtension = "ntexproject"
    public static let typeIdentifier = "io.github.theisegoria.neuraltexture.project"
    public static let currentFormatVersion = 1

    public struct Material: Codable, Sendable, Equatable {
        public var name: String
        /// Plain file-system path of the source folder (no security-scoped bookmark).
        public var folderPath: String?
        /// Encoded with `ChannelSource`'s own `Codable`, so fields added to it flow through.
        public var sources: [ChannelSource]
        public var settings: TrainingSettings
        public var length: TrainingLength
        public var isDemo: Bool
        public var trainingDevice: String?
        public var trainingSeconds: Double?

        public init(name: String, folderPath: String?, sources: [ChannelSource], settings: TrainingSettings,
                    length: TrainingLength = .standard, isDemo: Bool = false, trainingDevice: String? = nil, trainingSeconds: Double? = nil) {
            self.name = name; self.folderPath = folderPath; self.sources = sources; self.settings = settings
            self.length = length; self.isDemo = isDemo; self.trainingDevice = trainingDevice; self.trainingSeconds = trainingSeconds
        }
    }

    public struct ViewState: Codable, Sendable, Equatable {
        public var viewMode: String
        public var channel: ChannelRole
        public var mip: Int
        public var differenceGain: Double
        public var showInspector: Bool

        public init(viewMode: String = "sideBySide", channel: ChannelRole = .albedo, mip: Int = 0, differenceGain: Double = 8, showInspector: Bool = true) {
            self.viewMode = viewMode; self.channel = channel; self.mip = mip; self.differenceGain = differenceGain; self.showInspector = showInspector
        }
    }

    /// Present only in the autosaved session: where the session came from and whether it had unsaved edits.
    public struct Session: Codable, Sendable, Equatable {
        public var projectPath: String?
        public var edited: Bool
        public init(projectPath: String?, edited: Bool) { self.projectPath = projectPath; self.edited = edited }
    }

    public var formatVersion: Int
    public var materials: [Material]
    public var selectedMaterial: Int?
    public var view: ViewState
    public var session: Session?

    public init(materials: [Material] = [], selectedMaterial: Int? = nil, view: ViewState = ViewState(), session: Session? = nil) {
        formatVersion = Self.currentFormatVersion
        self.materials = materials; self.selectedMaterial = selectedMaterial; self.view = view; self.session = session
    }
}

/// A material's training history and last quality report (`history/<n>.json`).
public struct ProjectHistory: Codable, Sendable {
    public var samples: [TrainingSample]
    public var report: QualityReport?
    public init(samples: [TrainingSample] = [], report: QualityReport? = nil) { self.samples = samples; self.report = report }
}

public enum ProjectError: LocalizedError {
    case notAProject(URL)
    case newerFormat(Int)
    public var errorDescription: String? {
        switch self {
        case .notAProject(let url): "\(url.lastPathComponent) is not a Neural Texture Studio project."
        case .newerFormat(let v): "The project uses format version \(v), which is newer than this app supports."
        }
    }
}

/// An `.ntexproject` package in memory: `project.json` plus per-material models and histories.
public struct ProjectPackage: Sendable {
    public var file: ProjectFile
    /// Keyed by material index.
    public var models: [Int: NeuralTextureModel]
    public var histories: [Int: ProjectHistory]

    public init(file: ProjectFile, models: [Int: NeuralTextureModel] = [:], histories: [Int: ProjectHistory] = [:]) {
        self.file = file; self.models = models; self.histories = histories
    }

    static func modelPath(_ n: Int) -> String { "models/\(n).\(NTEXFormat.fileExtension)" }
    static func historyPath(_ n: Int) -> String { "history/\(n).json" }

    /// Writes the package atomically: into a temporary sibling, then swapped into place.
    public func write(to url: URL) throws {
        let fm = FileManager.default
        let parent = url.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        let staging = parent.appending(path: ".\(url.lastPathComponent).\(UUID().uuidString)")
        defer { try? fm.removeItem(at: staging) }
        try fm.createDirectory(at: staging.appending(path: "models"), withIntermediateDirectories: true)
        try fm.createDirectory(at: staging.appending(path: "history"), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(file).write(to: staging.appending(path: "project.json"))
        for (n, model) in models { try NTEXFormat.write(model, to: staging.appending(path: Self.modelPath(n))) }
        encoder.outputFormatting = [.sortedKeys]
        for (n, history) in histories { try encoder.encode(history).write(to: staging.appending(path: Self.historyPath(n))) }
        if fm.fileExists(atPath: url.path) {
            _ = try fm.replaceItemAt(url, withItemAt: staging)
        } else {
            try fm.moveItem(at: staging, to: url)
        }
    }

    /// Reads a package. Unreadable models or histories are skipped rather than failing the project.
    public static func read(from url: URL) throws -> ProjectPackage {
        let json = url.appending(path: "project.json")
        guard let data = try? Data(contentsOf: json) else { throw ProjectError.notAProject(url) }
        struct Version: Decodable { var formatVersion: Int }
        let version = try JSONDecoder().decode(Version.self, from: data).formatVersion
        guard version <= ProjectFile.currentFormatVersion else { throw ProjectError.newerFormat(version) }
        let file = try JSONDecoder().decode(ProjectFile.self, from: data)
        var package = ProjectPackage(file: file)
        for n in file.materials.indices {
            let modelURL = url.appending(path: modelPath(n))
            if FileManager.default.fileExists(atPath: modelURL.path), let model = try? NTEXFormat.read(modelURL) { package.models[n] = model }
            if let data = try? Data(contentsOf: url.appending(path: historyPath(n))),
               let history = try? JSONDecoder().decode(ProjectHistory.self, from: data) { package.histories[n] = history }
        }
        return package
    }

    /// Whether every source of a material still exists on disk.
    public static func sourcesExist(_ material: ProjectFile.Material) -> Bool {
        let fm = FileManager.default
        if let folder = material.folderPath, !fm.fileExists(atPath: folder) { return false }
        return !material.sources.isEmpty && material.sources.allSatisfy { fm.fileExists(atPath: $0.url.path) }
    }
}
