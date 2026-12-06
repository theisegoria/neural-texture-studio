import Foundation

/// What training a material will keep resident, computed on the CPU before any allocation, so the app
/// and the command line can show it (and refuse a run that cannot fit) before training starts.
///
/// The figures follow the trainer's actual allocations: the material itself (mip 0, f32, held by the
/// caller), the trainer's target store (the whole chain, or the coarse mips plus one or two tiles
/// when paged), the latent state (values, two Adam moments, the gradient and a stamp per cell) and the
/// batch staging and network buffers. On Apple silicon the GPU's buffers are unified memory, so this
/// is the whole footprint of a run, not a host/device split.
public struct TrainingMemoryPlan: Sendable, Hashable {
    public var size: Int
    public var outputs: Int
    public var backend: TrainingBackend
    /// Mip-0 tile extent when the targets are paged, nil when every mip is resident.
    public var tileSize: Int?
    /// The material's mip 0 as f32 (`MaterialTarget.texels`, held by the caller; the trainer shares it).
    public var materialBytes: Int
    /// The trainer's target store (one slot on the CPU, two on the GPU when paged).
    public var targetBytes: Int
    /// Latent values, Adam moments, gradient and stamps.
    public var latentBytes: Int
    /// Batch staging, corner tables, network parameters and the graph's intermediates.
    public var networkBytes: Int
    public var totalBytes: Int { materialBytes + targetBytes + latentBytes + networkBytes }
    /// Latent cells (every grid, shared grids counted once).
    public var latentCells: Int

    /// The budget the 4096² nine-role plan is tested against (GPU, default settings): 3 GiB.
    public static let budget4K = 3 << 30
    /// The budget the 8192² nine-role plan is tested against: 10 GiB, under half of a 24 GB machine.
    public static let budget8K = 10 << 30

    public init(size: Int, outputs: Int, settings: TrainingSettings) {
        self.size = size; self.outputs = outputs
        backend = settings.backend.resolved
        tileSize = TargetPager.tileSize(size: size, requested: settings.tiling)
        materialBytes = size * size * outputs * 4
        let slots = backend == .gpu && tileSize != nil ? 2 : 1
        targetBytes = TargetPager.slotFloats(size: size, outputs: outputs, tile: tileSize) * 4 * slots
        let (a, b) = settings.density.divisors
        var cells = 0
        for m in 0..<NeuralTextureModel.mipCount(forSize: size) where !(settings.sharesMipPairs && m % 2 == 1) {
            for d in [a, b] { let n = NeuralTextureModel.cells(size: size, mip: m, divisor: d); cells += n * n }
        }
        latentCells = cells
        // 4 f32 arrays of 8 channels per cell (value, m, v, gradient) and a 4-byte stamp.
        latentBytes = cells * (4 * 8 * 4 + 4)
        let batch = settings.batch, f = NeuralTextureModel.featureCount, h = settings.hiddenWidth
        let shape = NetworkShape(features: f, hidden: h, outputs: outputs)
        // Staging: features, feature gradient, targets, corner cells and weights, sample mip and texel,
        // sample error; then the graph (or Accelerate) intermediates: two hidden pre- and
        // post-activations and their gradients, the output and its error and gradient.
        let staging = batch * (2 * f + outputs + 16 + 3 + 1) * 4
        let intermediates = batch * (8 * h + 3 * outputs) * 4
        let parameters = shape.parameterCount * 4 * (backend == .gpu ? 7 : 4)
        networkBytes = staging + intermediates + parameters
    }

    public init(target: MaterialTarget, settings: TrainingSettings) {
        self.init(size: target.size, outputs: target.outputs, settings: settings)
    }

    /// The plan fits when its total stays under `fraction` of physical memory (other apps and the
    /// system keep the rest).
    public func fits(physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory, fraction: Double = 0.6) -> Bool {
        Double(totalBytes) <= Double(physicalMemory) * fraction
    }

    /// "2.3 GB (targets 0.4 GB paged by 1024² tiles, latents 0.9 GB, network 0.1 GB, material 1.1 GB)".
    public var summary: String {
        func gb(_ n: Int) -> String { ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .memory) }
        let paging = tileSize.map { " paged by \($0)² tiles" } ?? ""
        return "\(gb(totalBytes)) (material \(gb(materialBytes)), targets \(gb(targetBytes))\(paging), latents \(gb(latentBytes)), network \(gb(networkBytes)))"
    }
}
