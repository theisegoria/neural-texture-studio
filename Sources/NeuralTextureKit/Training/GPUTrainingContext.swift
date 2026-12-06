import Foundation
import Metal

/// GPU state shared by every training run in a process: one device and command queue, the training
/// kernels compiled once (`ntex_train.metal` and its six pipeline states), the compiled network
/// graphs keyed by shape and batch, and a pool of unified-memory buffers handed back when a trainer
/// finishes. A batch of materials therefore compiles the library and pipelines once and reuses the
/// same buffers for every material of the same size.
///
/// `NeuralTextureTrainer` uses `GPUTrainingContext.shared()` unless it is given a context. One trainer
/// at a time may hold a given network graph; concurrent trainers get their own.
public final class GPUTrainingContext: @unchecked Sendable {
    public let device: MTLDevice
    let queue: MTLCommandQueue
    let prepare, gather, scatter, adamLatents, adamParameters, accumulate: MTLComputePipelineState

    private let lock = NSLock()
    private var freeBuffers: [MTLBuffer] = []
    private var networks: [NetworkKey: [GraphMLP]] = [:]
    private var tally = Counters()
    /// Free buffers above this many bytes are released instead of pooled.
    public var poolLimit = 3 << 30

    /// What the pool did (for tests and the app's diagnostics).
    public struct Counters: Sendable, Equatable {
        public var buffersCreated = 0, buffersReused = 0, networksCreated = 0, networksReused = 0
    }
    public var counters: Counters { lock.withLock { tally } }

    private struct NetworkKey: Hashable { var shape: NetworkShape; var batch: Int }

    nonisolated(unsafe) private static var sharedContext: GPUTrainingContext?
    private static let sharedLock = NSLock()

    /// The process-wide context, created on first use.
    public static func shared() throws -> GPUTrainingContext {
        try sharedLock.withLock {
            if let sharedContext { return sharedContext }
            let context = try GPUTrainingContext()
            sharedContext = context
            return context
        }
    }

    public init(device: MTLDevice? = nil) throws {
        guard let device = device ?? MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw GPUTrainingError.unavailable
        }
        self.device = device; self.queue = queue
        let library = try device.makeLibrary(source: try Self.source(), options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw CocoaError(.featureUnsupported) }
            return try device.makeComputePipelineState(function: f)
        }
        prepare = try pipeline("ntex_prepare_parameters"); gather = try pipeline("ntex_gather")
        scatter = try pipeline("ntex_scatter"); adamLatents = try pipeline("ntex_adam_latents")
        adamParameters = try pipeline("ntex_adam_parameters"); accumulate = try pipeline("ntex_accumulate_errors")
    }

    static func source() throws -> String {
        guard let url = Bundle.module.url(forResource: "ntex_train", withExtension: "metal", subdirectory: "Training") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// A zeroed shared buffer of at least `bytes` (a pooled one when one fits within 25 %).
    func buffer(bytes: Int) throws -> MTLBuffer {
        let need = max(bytes, 16)
        let reused: MTLBuffer? = lock.withLock {
            var best: Int?
            for (i, b) in freeBuffers.enumerated() where b.length >= need && b.length <= need + need / 4 + 4096 {
                if best == nil || b.length < freeBuffers[best!].length { best = i }
            }
            guard let best else { tally.buffersCreated += 1; return nil }
            tally.buffersReused += 1
            return freeBuffers.remove(at: best)
        }
        if let reused { memset(reused.contents(), 0, need); return reused }
        guard let b = device.makeBuffer(length: need, options: .storageModeShared) else { throw GPUTrainingError.allocation }
        memset(b.contents(), 0, need)
        return b
    }

    /// Returns buffers to the pool (the newest are kept up to `poolLimit` bytes).
    func recycle(_ buffers: [MTLBuffer]) {
        lock.withLock {
            freeBuffers.append(contentsOf: buffers)
            var total = freeBuffers.reduce(0) { $0 + $1.length }
            while total > poolLimit, !freeBuffers.isEmpty { total -= freeBuffers.removeFirst().length }
        }
    }

    /// A compiled network graph for this shape and batch, reused when a previous trainer returned one.
    func network(shape: NetworkShape, batch: Int) throws -> GraphMLP {
        let key = NetworkKey(shape: shape, batch: batch)
        let cached: GraphMLP? = lock.withLock {
            if let n = networks[key]?.popLast() { tally.networksReused += 1; return n }
            tally.networksCreated += 1
            return nil
        }
        return try cached ?? GraphMLP(shape: shape, batch: batch, device: device, queue: queue)
    }

    func recycle(_ network: GraphMLP) {
        lock.withLock { networks[NetworkKey(shape: network.shape, batch: network.batch), default: []].append(network) }
    }

    /// Bytes held by pooled buffers that no trainer is using.
    public var pooledBytes: Int { lock.withLock { freeBuffers.reduce(0) { $0 + $1.length } } }

    /// Releases every pooled buffer and cached graph.
    public func purge() { lock.withLock { freeBuffers.removeAll(); networks.removeAll() } }

    /// Purges the shared context if one was created (an app calls this when its training queue empties).
    public static func purgeShared() { sharedLock.withLock { sharedContext }?.purge() }
}
