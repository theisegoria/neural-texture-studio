import Foundation

public struct TrainingProgress: Sendable {
    public var step: Int
    public var steps: Int
    /// Mean weighted squared error per texel over this step's batch.
    public var loss: Double
    public var elapsed: TimeInterval
    public var samplesPerSecond: Double
    public var quantizationAware: Bool
    public var fraction: Double { Double(step) / Double(max(steps, 1)) }
}

public enum TrainingControl: Sendable { case proceed, stop }

public enum TrainingError: LocalizedError {
    case invalidTarget(String), cancelled
    public var errorDescription: String? {
        switch self {
        case .invalidTarget(let why): "Cannot train this material: \(why)."
        case .cancelled: "Training was stopped."
        }
    }
}

/// Trains a `NeuralTextureModel` for one material.
///
/// Every step draws a batch of texels (mip by a texel-count-balanced distribution, position uniform),
/// gathers their bilinear latent features on the CPU, runs the shared network forward and backward
/// on the chosen backend, scatters the feature gradient back to the touched latent cells, and applies
/// Adam with a cosine-decayed rate (lazily, to touched cells only, for the latents). The final 30% of
/// steps see U8-quantized latents and half-precision weights with straight-through gradients, so the
/// exported model decodes like the trained one. With the CPU backend the result is bit-exact for a
/// fixed seed regardless of core count.
///
/// Memory: the trainer never copies the material's full mip chain. Targets live in one flat store
/// (`TargetPager`): the whole chain for materials below 4096², and from 4096² up (or when
/// `TrainingSettings.tiling` asks) only the coarse mips plus one tile of the fine mips, paged from the
/// material's mip 0 as training moves from tile to tile. `TrainingMemoryPlan` estimates the total.
public final class NeuralTextureTrainer {
    public let settings: TrainingSettings
    public let target: MaterialTarget
    public let backendKind: TrainingBackend
    public private(set) var step = 0

    private let shape: NetworkShape
    /// Extent of every trained mip.
    private let mipSizes: [Int]
    private let pager: TargetPager
    private var currentTile = 0
    /// Latent grid table: per (mip, kind) the first cell and the extent.
    private let gridCells: [(first: Int, cells: Int)]
    private let cellCount: Int
    private var parameters: [Float]
    private var parameterM: [Float], parameterV: [Float]
    /// Per-output loss weights in use: the user's role weights times the adaptive channel balance.
    private var outputWeights: [Float]
    private let userOutputWeights: [Float]
    /// Mip draw probabilities before the adaptive balance (texels^mipBalance, at least 2% each).
    private let baseMipProbabilities: [Double]
    /// Error sums since the last balance update.
    private var mipErrorSum: [Double], mipSampleCount: [Int], outputErrorSum: [Double]
    private let sampleMips: UnsafeMutablePointer<Int32>
    static let balanceInterval = 50
    /// The CPU path's network backend; nil when the whole step runs on the GPU.
    private let backend: MLPBackend?
    private let gpu: GPUTrainingPipeline?
    /// False when the latent and range pointers alias the GPU pipeline's shared buffers.
    private let ownsLatents: Bool
    // Hot-loop state lives in raw allocations (see gatherBatch).
    private let latentStorage, latentM, latentV, latentGradient: UnsafeMutablePointer<Float>
    private let rangeLo, rangeScale: UnsafeMutablePointer<Float>
    private let targetStorage: UnsafeMutablePointer<Float>
    /// Per mip: target window origin x, origin y, side and store offset (see `TargetWindow`).
    private let targetWindows: UnsafeMutablePointer<Int>
    private let gridFirst, gridExtent: UnsafeMutablePointer<Int>
    private let mipCDFStorage: UnsafeMutablePointer<Float>
    /// Per-sample corner cells (`batch * 8`, A corners then B) and their bilinear weights.
    private let cornerCells: UnsafeMutablePointer<Int32>, cornerWeights: UnsafeMutablePointer<Float>
    private let bucketRecords: UnsafeMutablePointer<Int32>
    /// Per (chunk, partition) record counts, then write cursors, for the parallel bucketing.
    private let bucketHistogram: UnsafeMutablePointer<Int>
    private let cellStamp: UnsafeMutablePointer<Int32>
    /// Per-sample drawn texel (x, y), for tests.
    private let sampleTexels: UnsafeMutablePointer<Int32>
    private let latentCount: Int
    private static let chunks = 16
    private static let partitions = 16
    /// Record chunks of the parallel bucketing (any count gives the same buckets).
    static let bucketChunks = 16
    /// Tests only: bucket the scatter records with the serial reference instead of the parallel sort.
    var serialBucketing = false

    public var totalSteps: Int { settings.steps }
    public var backendName: String {
        if let gpu { return "GPU · \(gpu.deviceName)" }
        return "CPU · Accelerate"
    }

    public convenience init(target: MaterialTarget, settings: TrainingSettings) throws {
        try self.init(target: target, settings: settings, context: nil)
    }

    /// `context` holds the GPU library, pipelines and reusable buffers; nil uses
    /// `GPUTrainingContext.shared()`. It is ignored by the CPU backend.
    public init(target: MaterialTarget, settings: TrainingSettings, context: GPUTrainingContext?) throws {
        guard target.size >= NeuralTextureModel.minimumSize, target.size.nonzeroBitCount == 1, target.size <= MaterialImporter.maximumSize else {
            throw TrainingError.invalidTarget("the extent must be a power of two from 16 to 8192")
        }
        guard target.outputs > 0 else { throw TrainingError.invalidTarget("it has no channels") }
        guard target.texels.allSatisfy(\.isFinite) else { throw TrainingError.invalidTarget("it contains non-finite values") }
        guard settings.steps > 0, settings.batch > 0 else { throw TrainingError.invalidTarget("steps and batch must be positive") }
        self.settings = settings
        self.target = target
        mipSizes = (0..<NeuralTextureModel.mipCount(forSize: target.size)).map { target.size >> $0 }
        shape = NetworkShape(features: NeuralTextureModel.featureCount, hidden: settings.hiddenWidth, outputs: target.outputs)
        pager = TargetPager(size: target.size, outputs: target.outputs,
                            tile: TargetPager.tileSize(size: target.size, requested: settings.tiling),
                            seed: settings.seed, tileSteps: settings.stepsPerTile)

        // Mip draw distribution: texels^balance, at least 2% each.
        var p = mipSizes.map { pow(Double($0 * $0), Double(settings.mipBalance)) }
        let sum = p.reduce(0, +)
        p = p.map { max($0 / sum, 0.02) }
        let total = p.reduce(0, +)
        var acc = 0.0
        var cdf = p.map { acc += $0 / total; return Float(acc) }
        cdf[cdf.count - 1] = 1
        mipCDFStorage = Self.allocate(cdf)
        baseMipProbabilities = p.map { $0 / total }
        mipErrorSum = [Double](repeating: 0, count: mipSizes.count); mipSampleCount = [Int](repeating: 0, count: mipSizes.count)
        outputErrorSum = [Double](repeating: 0, count: target.outputs)

        var cursor = 0
        var table: [(Int, Int)] = []
        let (aDiv, bDiv) = settings.density.divisors
        for m in 0..<mipSizes.count {
            for (kind, divisor) in [aDiv, bDiv].enumerated() {
                // Mip-pair sharing: an odd mip samples the grids of the even mip below it.
                if settings.sharesMipPairs && m % 2 == 1 { table.append(table[(m - 1) * 2 + kind]); continue }
                let cells = NeuralTextureModel.cells(size: target.size, mip: m, divisor: divisor)
                table.append((cursor, cells)); cursor += cells * cells
            }
        }
        gridCells = table
        gridFirst = Self.allocate(table.map(\.0)); gridExtent = Self.allocate(table.map(\.1))
        cellCount = cursor
        latentCount = cursor * NeuralTextureModel.latentChannels
        // The random stream draws every latent, then the weights (the latents go straight into their
        // final storage: no temporary copy of the largest array).
        var rng = SplitMix64(seed: settings.seed ^ 0x6E74_6578_7472_6169)
        var cpuLatents: UnsafeMutablePointer<Float>?
        if settings.backend.resolved != .gpu {
            let p = UnsafeMutablePointer<Float>.allocate(capacity: max(latentCount, 1))
            for i in 0..<latentCount { p[i] = 0.1 * rng.normal() }
            cpuLatents = p
        } else {
            // The GPU latents are drawn into their buffer once it exists (the same stream, restarted);
            // advance the stream past them here so the weights match the CPU path's.
            for _ in 0..<latentCount { _ = rng.normal() }
        }
        var params = [Float](repeating: 0, count: shape.parameterCount)
        for (l, dims) in shape.layers.enumerated() {
            let bound = 1 / Float(dims.inputs).squareRoot()
            for i in shape.weightOffset(l)..<shape.biasOffset(l) { params[i] = (2 * rng.uniform() - 1) * bound }
        }
        parameters = params
        parameterM = [Float](repeating: 0, count: params.count); parameterV = parameterM
        outputWeights = target.layout.entries.flatMap { e in Array(repeating: settings.weight(for: e.role), count: e.components) }
        userOutputWeights = outputWeights
        currentTile = pager.tile(forStep: 0)
        targetWindows = Self.allocate(pager.windows(tile: currentTile).flatMap { [$0.originX, $0.originY, $0.side, $0.offset] })
        sampleTexels = Self.allocate(repeating: 0, settings.batch * 2)

        backendKind = settings.backend.resolved
        if backendKind == .gpu {
            // The GPU owns the training state; the CPU-side pointers alias its shared buffers.
            let gpuContext = try context ?? GPUTrainingContext.shared()
            let pipeline = try GPUTrainingPipeline(.init(shape: shape, batch: settings.batch, size: target.size, cellCount: cursor,
                                                         grids: table, mipCDF: cdf, pager: pager, material: target.texels,
                                                         parameters: params, outputWeights: outputWeights, seed: settings.seed),
                                                   context: gpuContext)
            gpu = pipeline; backend = nil; ownsLatents = false
            latentStorage = pipeline.latents.contents().assumingMemoryBound(to: Float.self)
            var stream = SplitMix64(seed: settings.seed ^ 0x6E74_6578_7472_6169)
            for i in 0..<latentCount { latentStorage[i] = 0.1 * stream.normal() }
            rangeLo = pipeline.rangeLo.contents().assumingMemoryBound(to: Float.self)
            rangeScale = pipeline.rangeScale.contents().assumingMemoryBound(to: Float.self)
            latentM = Self.allocate(repeating: 0, 1); latentV = Self.allocate(repeating: 0, 1); latentGradient = Self.allocate(repeating: 0, 1)
            targetStorage = Self.allocate(repeating: 0, 1)
            cornerCells = Self.allocate(repeating: 0, 1); cornerWeights = Self.allocate(repeating: 0, 1)
            bucketRecords = Self.allocate(repeating: 0, 1); cellStamp = Self.allocate(repeating: -1, 1)
            bucketHistogram = Self.allocate(repeating: 0, 1)
            sampleMips = Self.allocate(repeating: 0, 1)
        } else {
            gpu = nil; backend = AccelerateMLP(shape: shape, batch: settings.batch); ownsLatents = true
            latentStorage = cpuLatents!
            rangeLo = Self.allocate(repeating: 0, table.count * 8); rangeScale = Self.allocate(repeating: 1, table.count * 8)
            latentM = Self.allocate(repeating: 0, latentCount); latentV = Self.allocate(repeating: 0, latentCount)
            latentGradient = Self.allocate(repeating: 0, latentCount)
            targetStorage = Self.allocate(repeating: 0, pager.slotFloats)
            pager.fillSlot(targetStorage, material: target.texels, tile: currentTile)
            cornerCells = Self.allocate(repeating: 0, settings.batch * 8)
            cornerWeights = Self.allocate(repeating: 0, settings.batch * 8)
            bucketRecords = Self.allocate(repeating: 0, settings.batch * 8)
            bucketHistogram = Self.allocate(repeating: 0, Self.bucketChunks * Self.partitions)
            cellStamp = Self.allocate(repeating: -1, cursor)
            sampleMips = Self.allocate(repeating: 0, settings.batch)
        }
    }

    deinit {
        if ownsLatents { for p in [latentStorage, rangeLo, rangeScale] { p.deallocate() } }
        for p in [latentM, latentV, latentGradient, targetStorage, mipCDFStorage, cornerWeights] { p.deallocate() }
        for p in [targetWindows, gridFirst, gridExtent] { p.deallocate() }
        for p in [cornerCells, bucketRecords, cellStamp, sampleMips, sampleTexels] { p.deallocate() }
        bucketHistogram.deallocate()
    }

    private static func allocate<T>(_ values: [T]) -> UnsafeMutablePointer<T> {
        let p = UnsafeMutablePointer<T>.allocate(capacity: max(values.count, 1))
        values.withUnsafeBufferPointer { p.initialize(from: $0.baseAddress!, count: values.count) }
        return p
    }
    private static func allocate<T>(repeating value: T, _ count: Int) -> UnsafeMutablePointer<T> {
        let p = UnsafeMutablePointer<T>.allocate(capacity: max(count, 1))
        p.initialize(repeating: value, count: max(count, 1))
        return p
    }

    /// Runs the remaining steps. `progress` is called about every `reportEvery` steps and at the end;
    /// return `.stop` to finish early (the model trained so far is still returned).
    public func train(reportEvery: Int = 50, progress: (TrainingProgress) -> TrainingControl = { _ in .proceed }) throws -> NeuralTextureModel {
        let start = Date()
        let firstStep = step
        while step < settings.steps {
            var loss = try runStep()
            step += 1
            if step % reportEvery == 0 || step == settings.steps {
                if let gpu {
                    // The only regular CPU-GPU sync point: up to `reportEvery` steps run back to back.
                    try gpu.waitIdle()
                    loss = gpu.loss(of: step - 1)
                }
                let elapsed = Date().timeIntervalSince(start)
                let report = TrainingProgress(step: step, steps: settings.steps, loss: loss, elapsed: elapsed,
                                              samplesPerSecond: Double((step - firstStep) * settings.batch) / max(elapsed, 1e-6),
                                              quantizationAware: isQuantizationAware)
                if progress(report) == .stop { break }
            }
        }
        return makeModel()
    }

    private var quantizeStep: Int { Int(Double(settings.steps) * Double(settings.quantizeFrom)) }
    private var isQuantizationAware: Bool { step >= quantizeStep }

    /// One optimisation step; returns the mean weighted squared error of the batch.
    func runStep() throws -> Double {
        let quantized = isQuantizationAware
        let refreshRanges = quantized && (step == quantizeStep || (step - quantizeStep) % 64 == 0)
        let progress = Float(step) / Float(settings.steps)
        let cosine = 0.5 * (1 + cos(Float.pi * progress))
        let t = Float(step + 1)
        let corr1 = 1 - pow(Adam.beta1, t), corr2 = 1 - pow(Adam.beta2, t)
        if step > 0, step % Self.balanceInterval == 0, settings.balanceExponent > 0 {
            if let gpu {
                try gpu.waitIdle()
                let stats = gpu.takeErrorStatistics()
                mipErrorSum = stats.mipError; mipSampleCount = stats.mipCount; outputErrorSum = stats.outputError
            }
            updateBalance()
        }
        if let gpu {
            if refreshRanges { try gpu.waitIdle(); updateRanges() }
            gpu.encodeStep(step, quantized: quantized, latentRate: settings.latentRate * cosine,
                           networkRate: settings.networkRate * cosine, corr1: corr1, corr2: corr2)
            return .nan
        }
        let backend = backend!
        if refreshRanges { updateRanges() }
        pageTargets()
        gatherBatch(quantized: quantized)
        var effective = parameters
        if quantized {
            for l in 0..<3 { for i in shape.weightOffset(l)..<shape.biasOffset(l) { effective[i] = Float(Float16(parameters[i])) } }
        }
        var gradient = [Float](repeating: 0, count: shape.parameterCount)
        let loss = try backend.run(parameters: effective, outputWeights: outputWeights, parameterGradient: &gradient)
        for s in 0..<settings.batch {
            let m = Int(sampleMips[s])
            mipErrorSum[m] += Double(backend.sampleError[s]); mipSampleCount[m] += 1
        }
        for (o, e) in backend.outputError.enumerated() { outputErrorSum[o] += e }
        let netRate = settings.networkRate * cosine
        for i in 0..<parameters.count {
            Adam.update(&parameters[i], gradient[i], &parameterM[i], &parameterV[i], rate: netRate, corr1: corr1, corr2: corr2)
        }
        scatterAndUpdateLatents(rate: settings.latentRate * cosine, corr1: corr1, corr2: corr2)
        return loss / Double(settings.batch)
    }

    // MARK: Batch assembly

    /// CPU path, paged materials: moves the target store to the tile of this step when it changes.
    private func pageTargets() {
        guard pager.isPaged, step % pager.phaseSteps == 0 else { return }
        let tile = pager.tile(forStep: step)
        guard tile != currentTile else { return }
        currentTile = tile
        pager.fillTile(targetStorage, material: target.texels, tile: tile)
        for (m, w) in pager.windows(tile: tile).enumerated() {
            targetWindows[m * 4] = w.originX; targetWindows[m * 4 + 1] = w.originY
            targetWindows[m * 4 + 2] = w.side; targetWindows[m * 4 + 3] = w.offset
        }
    }

    /// Tests only: the mip and texel of every sample of the last gathered batch (CPU path).
    var lastSamples: [(mip: Int, x: Int, y: Int)] {
        (0..<settings.batch).map { (Int(sampleMips[$0]), Int(sampleTexels[2 * $0]), Int(sampleTexels[2 * $0 + 1])) }
    }
    /// Tests only: the targets and features of sample `s` of the last gathered batch (CPU path).
    func lastSample(_ s: Int) -> (features: [Float], target: [Float]) {
        (Array(UnsafeBufferPointer(start: backend!.features + s * shape.features, count: shape.features)),
         Array(UnsafeBufferPointer(start: backend!.targets + s * shape.outputs, count: shape.outputs)))
    }
    /// Tests only: the GPU pipeline, when the GPU backend runs.
    var gpuPipeline: GPUTrainingPipeline? { gpu }
    var targetPager: TargetPager { pager }
    var latentGrids: [(first: Int, cells: Int)] { gridCells }

    private func gatherBatch(quantized: Bool) {
        let B = settings.batch, F = shape.features, O = shape.outputs
        let features = UncheckedSendable(backend!.features), targets = UncheckedSendable(backend!.targets)
        let seed = settings.seed, step = UInt64(self.step), size = target.size, mipCount = mipSizes.count
        // Raw pointers only inside the parallel loop: touching Swift arrays there retains and releases
        // their storage per access, and the atomic refcount traffic serializes the threads.
        let texels = UncheckedSendable(targetStorage), windows = UncheckedSendable(targetWindows)
        let texelOut = UncheckedSendable(sampleTexels)
        let first = UncheckedSendable(gridFirst), extents = UncheckedSendable(gridExtent)
        let cdf = UncheckedSendable(mipCDFStorage)
        let lo = UncheckedSendable(rangeLo), scale = UncheckedSendable(rangeScale)
        let lat = UncheckedSendable(latentStorage)
        let cellOut = UncheckedSendable(cornerCells), weightOut = UncheckedSendable(cornerWeights)
        let mipOut = UncheckedSendable(sampleMips)
        DispatchQueue.concurrentPerform(iterations: Self.chunks) { chunk in
            var rng = SplitMix64(seed: seed &* 0x9E37_79B9_7F4A_7C15 &+ (step << 20) &+ UInt64(chunk))
            let begin = B * chunk / Self.chunks, end = B * (chunk + 1) / Self.chunks
            for s in begin..<end {
                let r = rng.uniform()
                var mip = 0
                while mip + 1 < mipCount && r >= cdf.value[mip] { mip += 1 }
                mipOut.value[s] = Int32(mip)
                let extent = size >> mip
                // The mip's target window (the whole mip unless it is paged): below(side) == below(extent).
                let w = windows.value + mip * 4
                let x = w[0] + rng.below(w[2]), y = w[1] + rng.below(w[2])
                texelOut.value[2 * s] = Int32(x); texelOut.value[2 * s + 1] = Int32(y)
                let u = (Float(x) + 0.5) / Float(extent), v = (Float(y) + 0.5) / Float(extent)
                let row = features.value + s * F
                var fx: Float = 0, fy: Float = 0
                for kind in 0..<2 {
                    let g = mip * 2 + kind, cells = extents.value[g]
                    let fp = Footprint(cells: cells, gx: u * Float(cells) - 0.5, gy: v * Float(cells) - 0.5)
                    if kind == 0 { fx = fp.fx; fy = fp.fy }
                    var acc = SIMD8<Float>()
                    for j in 0..<4 {
                        let cell = first.value[g] + fp.cell(j), w = fp.weight(j)
                        cellOut.value[s * 8 + kind * 4 + j] = Int32(cell)
                        weightOut.value[s * 8 + kind * 4 + j] = w
                        let base = lat.value + cell * 8
                        var value = SIMD8<Float>(base[0], base[1], base[2], base[3], base[4], base[5], base[6], base[7])
                        if quantized {
                            // Lane by lane: the generic SIMD clamp did not inline and dominated this loop.
                            let l = lo.value + g * 8, sc = scale.value + g * 8
                            for c in 0..<8 {
                                let code = min(max(((value[c] - l[c]) / sc[c] * 255).rounded(.toNearestOrAwayFromZero), 0), 255)
                                value[c] = code * (1 / 255) * sc[c] + l[c]
                            }
                        }
                        acc += w * value
                    }
                    for c in 0..<8 { row[kind * 8 + c] = acc[c] }
                }
                NeuralTextureModel.writeEncoding(mip: mip, fx: fx, fy: fy, into: row)
                let src = texels.value + w[3] + ((y - w[1]) * w[2] + (x - w[0])) * O, t = targets.value + s * O
                t.update(from: src, count: O)
            }
        }
    }

    /// Buckets record indices `0..<records` by partition `cell * partitions / totalCells`, stable (record
    /// order inside each bucket). Writes the bucket bounds (`partitions + 1` entries) to `bounds`.
    /// Serial reference for `bucketRecordsParallel`.
    static func bucketRecordsSerial(cells: UnsafePointer<Int32>, records: Int, totalCells: Int, partitions P: Int,
                                    into out: UnsafeMutablePointer<Int32>, bounds: inout [Int]) {
        bounds = [Int](repeating: 0, count: P + 1)
        for r in 0..<records { bounds[Int(cells[r]) * P / totalCells + 1] += 1 }
        for p in 0..<P { bounds[p + 1] += bounds[p] }
        var cursor = bounds
        for r in 0..<records {
            let p = Int(cells[r]) * P / totalCells
            out[cursor[p]] = Int32(r); cursor[p] += 1
        }
    }

    /// The same stable bucketing as `bucketRecordsSerial`, as a parallel counting sort: each of `chunks`
    /// contiguous record ranges counts its partitions, a prefix sum in (partition, chunk) order gives each
    /// chunk its write cursor per bucket, and the chunks then write their records in order. Every record
    /// lands exactly where the serial pass puts it, whatever the chunk count or scheduling.
    static func bucketRecordsParallel(cells: UnsafePointer<Int32>, records: Int, totalCells: Int, partitions P: Int,
                                      chunks C: Int, histogram: UnsafeMutablePointer<Int>,
                                      into out: UnsafeMutablePointer<Int32>, bounds: inout [Int]) {
        let cellsIn = UncheckedSendable(cells), hist = UncheckedSendable(histogram), dst = UncheckedSendable(out)
        DispatchQueue.concurrentPerform(iterations: C) { c in
            let h = hist.value + c * P
            h.update(repeating: 0, count: P)
            for r in records * c / C..<records * (c + 1) / C { h[Int(cellsIn.value[r]) * P / totalCells] += 1 }
        }
        bounds = [Int](repeating: 0, count: P + 1)
        var running = 0
        for p in 0..<P {
            bounds[p] = running
            for c in 0..<C { let n = histogram[c * P + p]; histogram[c * P + p] = running; running += n }
        }
        bounds[P] = running
        DispatchQueue.concurrentPerform(iterations: C) { c in
            let cursor = hist.value + c * P
            for r in records * c / C..<records * (c + 1) / C {
                let p = Int(cellsIn.value[r]) * P / totalCells
                dst.value[cursor[p]] = Int32(r); cursor[p] += 1
            }
        }
    }

    /// Scatters the feature gradient into the touched cells and updates them with Adam. Cells are split
    /// into fixed partitions; each partition replays the batch's records in order, so the result does
    /// not depend on scheduling.
    private func scatterAndUpdateLatents(rate: Float, corr1: Float, corr2: Float) {
        let F = shape.features
        let P = Self.partitions
        // Bucket record indices by partition (stable order).
        var counts: [Int] = []
        if serialBucketing {
            Self.bucketRecordsSerial(cells: cornerCells, records: settings.batch * 8, totalCells: cellCount, partitions: P,
                                     into: bucketRecords, bounds: &counts)
        } else {
            Self.bucketRecordsParallel(cells: cornerCells, records: settings.batch * 8, totalCells: cellCount, partitions: P,
                                       chunks: Self.bucketChunks, histogram: bucketHistogram, into: bucketRecords, bounds: &counts)
        }
        let stamp = Int32(truncatingIfNeeded: step)
        let dx = UncheckedSendable(backend!.featureGradient)
        let L = UncheckedSendable(latentStorage), M = UncheckedSendable(latentM), V = UncheckedSendable(latentV)
        let G = UncheckedSendable(latentGradient), S = UncheckedSendable(cellStamp)
        let cells = UncheckedSendable(cornerCells), weights = UncheckedSendable(cornerWeights)
        let records = UncheckedSendable(bucketRecords), bounds = UncheckedSendable(counts)
        DispatchQueue.concurrentPerform(iterations: P) { p in
            var touched: [Int] = []
            touched.reserveCapacity(bounds.value[p + 1] - bounds.value[p])
            for k in bounds.value[p]..<bounds.value[p + 1] {
                let record = Int(records.value[k]), cell = Int(cells.value[record]), w = weights.value[record]
                let sample = record >> 3, kind = (record & 7) >> 2
                let g = dx.value + sample * F + kind * 8, dst = G.value + cell * 8
                if S.value[cell] != stamp { S.value[cell] = stamp; touched.append(cell) }
                for c in 0..<8 { dst[c] += w * g[c] }
            }
            let one = SIMD8<Float>(repeating: 1)
            for cell in touched {
                let i = cell * 8
                let g = SIMD8<Float>(UnsafeBufferPointer(start: G.value + i, count: 8))
                var m = SIMD8<Float>(UnsafeBufferPointer(start: M.value + i, count: 8))
                var v = SIMD8<Float>(UnsafeBufferPointer(start: V.value + i, count: 8))
                var x = SIMD8<Float>(UnsafeBufferPointer(start: L.value + i, count: 8))
                m = Adam.beta1 * m + (1 - Adam.beta1) * g
                v = Adam.beta2 * v + (1 - Adam.beta2) * g * g
                x -= rate * (m / corr1) / ((v / corr2).squareRoot() + Adam.epsilon * one)
                for c in 0..<8 { M.value[i + c] = m[c]; V.value[i + c] = v[c]; L.value[i + c] = x[c]; G.value[i + c] = 0 }
            }
        }
    }

    /// Adaptive balance: scales each mip's draw probability and each channel's loss weight by
    /// (its error since the last update / the average)^γ, clamped to [0.5, 3]. Hard channels and coarse
    /// mips get more of the optimiser's attention, so their errors move toward the others'.
    private func updateBalance() {
        defer {
            for i in mipErrorSum.indices { mipErrorSum[i] = 0; mipSampleCount[i] = 0 }
            for i in outputErrorSum.indices { outputErrorSum[i] = 0 }
        }
        let gamma = Double(settings.balanceExponent), outputs = target.outputs
        func factor(_ ratio: Double) -> Double { min(max(pow(max(ratio, 1e-9), gamma), 0.5), 3) }

        var probabilities = baseMipProbabilities
        if mipSampleCount.allSatisfy({ $0 > 0 }) {
            let mse = mipSampleCount.indices.map { mipErrorSum[$0] / Double(mipSampleCount[$0] * outputs) }
            let average = zip(baseMipProbabilities, mse).reduce(0) { $0 + $1.0 * $1.1 }
            if average > 0 {
                probabilities = zip(baseMipProbabilities, mse).map { $0 * factor($1 / average) }
                let sum = probabilities.reduce(0, +)
                probabilities = probabilities.map { max($0 / sum, 0.02) }
            }
        }
        let total = probabilities.reduce(0, +)
        var acc = 0.0
        var cdf = probabilities.map { acc += $0 / total; return Float(acc) }
        cdf[cdf.count - 1] = 1
        for (i, v) in cdf.enumerated() { mipCDFStorage[i] = v }

        let samples = Double(mipSampleCount.reduce(0, +))
        var weights = userOutputWeights
        if samples > 0 {
            let entries = target.layout.entries
            let roleMSE = entries.map { e in (0..<e.components).reduce(0) { $0 + outputErrorSum[e.firstOutput + $1] } / (Double(e.components) * samples) }
            let average = roleMSE.reduce(0, +) / Double(roleMSE.count)
            if average > 0 {
                for (e, mse) in zip(entries, roleMSE) {
                    for c in 0..<e.components { weights[e.firstOutput + c] *= Float(factor(mse / average)) }
                }
                // Keep the loss scale: the weights sum to the user's.
                let scale = userOutputWeights.reduce(0, +) / max(weights.reduce(0, +), 1e-12)
                weights = weights.map { $0 * scale }
            }
        }
        outputWeights = weights
        gpu?.setBalance(mipCDF: cdf, outputWeights: weights)
    }

    /// Per-grid, per-channel latent ranges used for quantization.
    private func updateRanges() {
        let first = UncheckedSendable(gridFirst), extents = UncheckedSendable(gridExtent)
        let L = UncheckedSendable(latentStorage), lo = UncheckedSendable(rangeLo), scale = UncheckedSendable(rangeScale)
        DispatchQueue.concurrentPerform(iterations: gridCells.count) { g in
            var low = SIMD8<Float>(repeating: .greatestFiniteMagnitude), high = SIMD8<Float>(repeating: -.greatestFiniteMagnitude)
            let begin = first.value[g], cells = extents.value[g]
            for cell in begin..<begin + cells * cells {
                let v = SIMD8<Float>(UnsafeBufferPointer(start: L.value + cell * 8, count: 8))
                low = pointwiseMin(low, v); high = pointwiseMax(high, v)
            }
            for c in 0..<8 { lo.value[g * 8 + c] = low[c]; scale.value[g * 8 + c] = max(high[c] - low[c], 1e-8) }
        }
    }

    // MARK: Export

    /// The model as trained so far, quantized for export (U8 latents, half weights).
    public func makeModel() -> NeuralTextureModel {
        if let gpu {
            try? gpu.waitIdle()
            parameters = gpu.parameters()
        }
        updateRanges()
        var grids: [[NeuralTextureModel.LatentGrid]] = []
        for m in 0..<mipSizes.count {
            var pair: [NeuralTextureModel.LatentGrid] = []
            for kind in 0..<2 {
                let gi = m * 2 + kind, g = gridCells[gi]
                let lo = Array(UnsafeBufferPointer(start: rangeLo + gi * 8, count: 8))
                let scale = Array(UnsafeBufferPointer(start: rangeScale + gi * 8, count: 8))
                var codes = [UInt8](repeating: 0, count: g.cells * g.cells * 8)
                for i in 0..<codes.count {
                    let c = i % 8
                    codes[i] = Quantizer.code(latentStorage[g.first * 8 + i], lo: lo[c], scale: scale[c])
                }
                pair.append(.init(cells: g.cells, scale: scale, offset: lo, codes: codes))
            }
            grids.append(pair)
        }
        let layers = shape.layers.enumerated().map { l, dims in
            NeuralTextureModel.Layer(inputs: dims.inputs, outputs: dims.outputs,
                                     weights: parameters[shape.weightOffset(l)..<shape.biasOffset(l)].map { Float16($0) },
                                     biases: Array(parameters[shape.biasOffset(l)..<shape.biasOffset(l) + dims.outputs]))
        }
        let (a, b) = settings.density.divisors
        return NeuralTextureModel(name: target.name, size: target.size, layout: target.layout, aDivisor: a, bDivisor: b,
                                  hiddenWidth: settings.hiddenWidth, grids: grids, layers: layers)
    }
}

enum Quantizer {
    @inline(__always) static func code(_ v: Float, lo: Float, scale: Float) -> UInt8 {
        UInt8(min(max(((v - lo) / scale * 255).rounded(), 0), 255))
    }
    @inline(__always) static func roundTrip(_ v: Float, lo: Float, scale: Float) -> Float {
        Float(code(v, lo: lo, scale: scale)) * (1 / 255) * scale + lo
    }
}

enum Adam {
    static let beta1: Float = 0.9, beta2: Float = 0.999, epsilon: Float = 1e-8
    @inline(__always)
    static func update(_ p: inout Float, _ g: Float, _ m: inout Float, _ v: inout Float, rate: Float, corr1: Float, corr2: Float) {
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        p -= rate * (m / corr1) / ((v / corr2).squareRoot() + epsilon)
    }
}

/// SplitMix64: small, fast and fully deterministic.
struct SplitMix64 {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Float { Float(next() >> 40) * (1 / 16_777_216) }
    mutating func below(_ n: Int) -> Int { Int(((next() >> 32) &* UInt64(n)) >> 32) }
    mutating func normal() -> Float {
        let u1 = max(uniform(), 1e-7), u2 = uniform()
        return (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2)
    }
}
