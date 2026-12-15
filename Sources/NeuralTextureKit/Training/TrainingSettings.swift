import Foundation
import Metal

public enum TrainingBackend: String, CaseIterable, Codable, Sendable, Identifiable {
    /// The GPU when Metal is available, otherwise the CPU.
    case automatic
    /// MPSGraph on the GPU runs the network; the CPU gathers and updates latents.
    case gpu
    /// Accelerate on the CPU (deterministic for a fixed seed).
    case cpu

    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .automatic: "Automatic"
        case .gpu: "GPU (MPSGraph)"
        case .cpu: "CPU (Accelerate)"
        }
    }
    public var resolved: TrainingBackend {
        guard self == .automatic else { return self }
        return MTLCreateSystemDefaultDevice() == nil ? .cpu : .gpu
    }
}

public struct TrainingSettings: Codable, Sendable, Hashable {
    public var density: LatentDensity = .quality
    /// Width of the two hidden layers (32 is the compact real-time decoder; 64 trades decode cost for quality).
    public var hiddenWidth: Int = 32
    public var steps: Int = 6000
    /// Texel samples per step.
    public var batch: Int = 16384
    public var seed: UInt64 = 1
    public var latentRate: Float = 0.02
    public var networkRate: Float = 0.003
    /// Fraction of the run after which latents and weights train quantization-aware (U8 latents,
    /// half weights, straight-through gradients).
    public var quantizeFrom: Float = 0.7
    /// Mip draw probability is proportional to texels^balance (at least 2% per mip).
    public var mipBalance: Float = 0.5
    /// Adaptive balance exponent γ: every 50 steps, each mip's draw probability and each channel's loss
    /// weight are scaled by (its running error / the average)^γ, clamped to [0.5, 3], which pulls the
    /// errors of hard channels and coarse mips toward the rest. nil means the default; 0 disables it.
    public var adaptiveBalance: Float?
    public var balanceExponent: Float { adaptiveBalance ?? 0.5 }
    /// Loss weight per role (default 1).
    public var roleWeights: [ChannelRole: Float] = [:]
    /// Opt-in, off by default (nil): mip pairs share latent grids, as in Vaidyanathan et al. 2023,
    /// so mip 2k + 1 samples mip 2k's grids (twice the latent density for the odd mips, no grids of
    /// their own; about 20 % fewer latent bytes). Both backends. The trained model decodes in memory
    /// and exports losslessly to `.ntexbc` (minor 1, mip-paired codecs). `.ntex` 1.x stores one grid
    /// pair per mip at that mip's own extent, so writing `.ntex` goes through
    /// `NeuralTextureModel.materializingSharedGrids()`, which box-filters the shared grids into that
    /// layout (an approximation).
    public var mipPairSharing: Bool?
    public var sharesMipPairs: Bool { mipPairSharing ?? false }
    /// Target paging for large materials: the mip-0 tile extent the trainer keeps resident. nil is
    /// automatic (1024 from 4096² up, unpaged below), 0 never pages, any other value is rounded down
    /// to a power of two (at least size / 16). Paging bounds the trainer's own target memory to the
    /// coarse mips plus two tiles; see `TrainingMemoryPlan`.
    public var tiling: Int?
    /// Number of consecutive training steps spent on a tile before the next seeded draw.
    /// Absent in older saved projects. The default retains the four-step schedule.
    public enum TileSteps: Int, CaseIterable, Codable, Sendable, Hashable {
        case one = 1, two = 2, four = 4
    }
    public var tileSteps: TileSteps?
    public var stepsPerTile: TileSteps { tileSteps ?? .four }
    public var backend: TrainingBackend = .automatic

    public init() {}

    public init(density: LatentDensity, quality: TrainingLength = .standard, size: Int, backend: TrainingBackend = .automatic) {
        self.density = density
        self.backend = backend
        batch = backend.resolved == .gpu ? 32768 : 8192
        steps = quality.steps(size: size, batch: batch)
    }

    public func weight(for role: ChannelRole) -> Float { roleWeights[role] ?? 1 }
}

/// How long to train, as samples per mip-0 texel.
public enum TrainingLength: String, CaseIterable, Codable, Sendable, Identifiable {
    case preview, standard, thorough
    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .preview: "Preview"
        case .standard: "Standard"
        case .thorough: "Thorough"
        }
    }
    var samplesPerTexel: Double {
        switch self {
        case .preview: 24
        case .standard: 120
        case .thorough: 400
        }
    }
    public func steps(size: Int, batch: Int) -> Int {
        // Small materials need relatively more passes for the shared network to converge.
        let texels = Double(size * size) * 1.35
        let samples = max(texels * samplesPerTexel, Double(batch) * minimumSteps)
        return Int((samples / Double(batch)).rounded(.up))
    }
    private var minimumSteps: Double {
        switch self {
        case .preview: 600
        case .standard: 3000
        case .thorough: 8000
        }
    }
}

/// Named latent density and network width pairs. Quality+ widens the network to 64: on the 256² demo
/// it gains 1.6 dB mean PSNR (1.9 dB on cavity) for 4% more bytes, at twice the decode cost.
public enum QualityPreset: String, CaseIterable, Codable, Sendable, Identifiable {
    case qualityPlus = "quality-plus", quality, balanced, compact
    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .qualityPlus: "Quality+"
        case .quality: "Quality"
        case .balanced: "Balanced"
        case .compact: "Compact"
        }
    }
    public var density: LatentDensity {
        switch self {
        case .qualityPlus, .quality: .quality
        case .balanced: .balanced
        case .compact: .compact
        }
    }
    public var hiddenWidth: Int { self == .qualityPlus ? 64 : 32 }
    public var detail: String { "\(density.divisors.a)/\(density.divisors.b) · width \(hiddenWidth)" }

    /// The preset matching a density and width, if any.
    public init?(density: LatentDensity, hiddenWidth: Int) {
        guard let match = Self.allCases.first(where: { $0.density == density && $0.hiddenWidth == hiddenWidth }) else { return nil }
        self = match
    }

    public func apply(to settings: inout TrainingSettings) {
        settings.density = density
        settings.hiddenWidth = hiddenWidth
    }
}
