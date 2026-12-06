import Foundation
import Metal
import MetalPerformanceShaders

/// Runs whole training steps on the GPU: the texel gather, the network (an MPSGraph), the latent
/// scatter and both Adam updates are encoded into one command buffer per step, and steps are queued
/// back to back. The CPU only waits when it reports progress, refreshes quantization ranges, moves to
/// the next target tile (paged materials) or exports.
///
/// The library, pipeline states, network graph and buffers come from a `GPUTrainingContext` and go
/// back to it when the pipeline is released, so a batch of materials reuses them.
final class GPUTrainingPipeline {
    /// Mirrors `NTEXTrainStep` in ntex_train.metal.
    struct StepConstants {
        var batch: UInt32 = 0, features: UInt32 = 0, outputs: UInt32 = 0, mips: UInt32 = 0
        var size: UInt32 = 0, quantized: UInt32 = 0, stamp: UInt32 = 0, cellCount: UInt32 = 0
        var parameterCount: UInt32 = 0, pad0: UInt32 = 0, pad1: UInt32 = 0, pad2: UInt32 = 0
        var seed = SIMD2<UInt32>(0, 0)
        var stepSeed = SIMD2<UInt32>(0, 0)
        var latentRate: Float = 0, networkRate: Float = 0, corr1: Float = 0, corr2: Float = 0
    }

    let network: GraphMLP
    let context: GPUTrainingContext
    let latents, latentM, latentV, latentGradient, stamps: MTLBuffer
    let rangeLo, rangeScale: MTLBuffer
    private let grids, mipCDF, cornerCells, cornerWeights: MTLBuffer
    let master: MTLBuffer
    private let parameterM, parameterV, isWeight, lossRing: MTLBuffer
    let sampleMips, sampleTexels: MTLBuffer
    private let mipError, mipCount, outputErrorSum: MTLBuffer
    /// Target store: one slot when unpaged, two (double-buffered tiles) when paged.
    let targetSlots: [MTLBuffer]
    private var lastUse: [MTLCommandBuffer?]
    private(set) var currentSlot = 0
    private(set) var currentTile = 0
    private(set) var windows: [SIMD4<UInt32>]
    private let pager: TargetPager
    private let material: [Float]
    private var base = StepConstants()
    private var last: MTLCommandBuffer?
    private static let ringSize = 256

    var deviceName: String { context.device.name }

    struct Setup {
        var shape: NetworkShape
        var batch: Int
        var size: Int
        var cellCount: Int
        var grids: [(first: Int, cells: Int)]
        var mipCDF: [Float]
        var pager: TargetPager
        /// The material's mip 0 (`MaterialTarget.texels`); shared, not copied.
        var material: [Float]
        var parameters: [Float]
        var outputWeights: [Float]
        var seed: UInt64
    }

    init(_ s: Setup, context: GPUTrainingContext) throws {
        self.context = context
        network = try context.network(shape: s.shape, batch: s.batch)
        pager = s.pager; material = s.material
        func buffer(bytes: Int) throws -> MTLBuffer { try context.buffer(bytes: bytes) }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            let b = try buffer(bytes: values.count * MemoryLayout<T>.stride)
            values.withUnsafeBytes { if let p = $0.baseAddress { b.contents().copyMemory(from: p, byteCount: $0.count) } }
            return b
        }

        let latentBytes = s.cellCount * 8 * 4
        latents = try buffer(bytes: latentBytes)
        latentM = try buffer(bytes: latentBytes); latentV = try buffer(bytes: latentBytes); latentGradient = try buffer(bytes: latentBytes)
        stamps = try buffer(bytes: s.cellCount * 4)
        rangeLo = try buffer(bytes: s.grids.count * 32)
        rangeScale = try buffer([Float](repeating: 1, count: s.grids.count * 8))
        grids = try buffer(s.grids.flatMap { [UInt32($0.first), UInt32($0.cells)] })
        mipCDF = try buffer(s.mipCDF)
        cornerCells = try buffer(bytes: s.batch * 8 * 4); cornerWeights = try buffer(bytes: s.batch * 8 * 4)
        master = try buffer(s.parameters)
        parameterM = try buffer(bytes: s.parameters.count * 4); parameterV = try buffer(bytes: s.parameters.count * 4)
        var mask = [UInt8](repeating: 0, count: s.parameters.count)
        for l in 0..<3 { for i in s.shape.weightOffset(l)..<s.shape.biasOffset(l) { mask[i] = 1 } }
        isWeight = try buffer(mask)
        lossRing = try buffer(bytes: Self.ringSize * 4)
        sampleMips = try buffer(bytes: s.batch * 4); sampleTexels = try buffer(bytes: s.batch * 8)
        mipError = try buffer(bytes: s.mipCDF.count * 4); mipCount = try buffer(bytes: s.mipCDF.count * 4)
        outputErrorSum = try buffer(bytes: s.shape.outputs * 4)
        let weightBuffer = network.weightBuffer
        s.outputWeights.withUnsafeBytes { weightBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }

        // Targets: the whole chain, or the resident mips plus the first tile; the second slot shares
        // the resident part and receives the next tile while the GPU still reads the first.
        let slotBytes = s.pager.slotFloats * 4
        var slots = [try buffer(bytes: slotBytes)]
        currentTile = s.pager.tile(forStep: 0)
        s.pager.fillSlot(slots[0].contents().assumingMemoryBound(to: Float.self), material: s.material, tile: currentTile)
        if s.pager.isPaged {
            let second = try buffer(bytes: slotBytes)
            second.contents().copyMemory(from: slots[0].contents(), byteCount: s.pager.residentFloats * 4)
            slots.append(second)
        }
        targetSlots = slots
        lastUse = Array(repeating: nil, count: slots.count)
        windows = Self.pack(s.pager.windows(tile: currentTile))

        base.batch = UInt32(s.batch); base.features = UInt32(s.shape.features); base.outputs = UInt32(s.shape.outputs)
        base.mips = UInt32(s.mipCDF.count); base.size = UInt32(s.size); base.cellCount = UInt32(s.cellCount)
        base.parameterCount = UInt32(s.parameters.count)
        base.seed = SIMD2(UInt32(truncatingIfNeeded: s.seed), UInt32(truncatingIfNeeded: s.seed >> 32))
    }

    deinit {
        last?.waitUntilCompleted()
        context.recycle([latents, latentM, latentV, latentGradient, stamps, rangeLo, rangeScale, grids, mipCDF,
                         cornerCells, cornerWeights, master, parameterM, parameterV, isWeight, lossRing, sampleMips,
                         sampleTexels, mipError, mipCount, outputErrorSum] + targetSlots)
        context.recycle(network)
    }

    private static func pack(_ w: [TargetWindow]) -> [SIMD4<UInt32>] {
        w.map { SIMD4(UInt32($0.originX), UInt32($0.originY), UInt32($0.side), UInt32($0.offset)) }
    }

    /// Paged materials: moves to the tile of `step` when it changes, refilling the idle slot once the
    /// GPU no longer reads it.
    private func pageTargets(for step: Int) {
        guard pager.isPaged, step % TargetPager.phaseSteps == 0 else { return }
        let tile = pager.tile(forStep: step)
        guard tile != currentTile else { return }
        let next = 1 - currentSlot
        lastUse[next]?.waitUntilCompleted()
        pager.fillTile(targetSlots[next].contents().assumingMemoryBound(to: Float.self), material: material, tile: tile)
        currentSlot = next; currentTile = tile
        windows = Self.pack(pager.windows(tile: tile))
    }

    /// Queues one step. Rates are the already-scheduled values; corr1/corr2 are Adam's bias corrections.
    func encodeStep(_ step: Int, quantized: Bool, latentRate: Float, networkRate: Float, corr1: Float, corr2: Float) {
        encode(step, quantized: quantized, latentRate: latentRate, networkRate: networkRate, corr1: corr1, corr2: corr2,
               testFeatureGradient: nil)
    }

    private func encode(_ step: Int, quantized: Bool, latentRate: Float, networkRate: Float, corr1: Float, corr2: Float,
                        testFeatureGradient: [Float]?) {
        pageTargets(for: step)
        var k = base
        k.quantized = quantized ? 1 : 0
        k.stamp = UInt32(truncatingIfNeeded: step + 1)
        k.stepSeed = SIMD2(UInt32(truncatingIfNeeded: step), 0)
        k.latentRate = latentRate; k.networkRate = networkRate; k.corr1 = corr1; k.corr2 = corr2
        let commandBuffer = MPSCommandBuffer(from: context.queue)
        let batch = Int(k.batch), parameters = Int(k.parameterCount)
        var windowTable = windows

        func dispatch(_ state: MTLComputePipelineState, _ threads: Int, _ buffers: [MTLBuffer?], windowsAt: Int? = nil) {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
            encoder.setComputePipelineState(state)
            encoder.setBytes(&k, length: MemoryLayout<StepConstants>.stride, index: 0)
            for (i, b) in buffers.enumerated() where b != nil { encoder.setBuffer(b, offset: 0, index: i + 1) }
            if let windowsAt { encoder.setBytes(&windowTable, length: windowTable.count * MemoryLayout<SIMD4<UInt32>>.stride, index: windowsAt) }
            let width = min(state.maxTotalThreadsPerThreadgroup, 256)
            encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            encoder.endEncoding()
        }

        let c = context
        dispatch(c.prepare, parameters, [master, isWeight, network.parameterBuffer])
        // Buffer 7 is the per-mip target window table (setBytes).
        dispatch(c.gather, batch, [latents, rangeLo, rangeScale, grids, mipCDF, targetSlots[currentSlot], nil,
                                   network.featureBuffer, network.targetBuffer, cornerCells, cornerWeights, sampleMips, sampleTexels],
                 windowsAt: 7)
        if let testFeatureGradient {
            testFeatureGradient.withUnsafeBytes { network.featureGradientBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        } else {
            network.encode(to: commandBuffer)
            if let blit = commandBuffer.makeBlitCommandEncoder() {
                blit.copy(from: network.lossBuffer, sourceOffset: 0, to: lossRing, destinationOffset: (step % Self.ringSize) * 4, size: 4)
                blit.endEncoding()
            }
            dispatch(c.accumulate, max(batch, Int(k.outputs)), [network.sampleErrorBuffer, sampleMips, network.outputErrorBuffer,
                                                               mipError, mipCount, outputErrorSum])
        }
        dispatch(c.scatter, batch * 8, [network.featureGradientBuffer, cornerCells, cornerWeights, latentGradient, stamps])
        if testFeatureGradient == nil {
            dispatch(c.adamLatents, Int(k.cellCount), [latents, latentM, latentV, latentGradient, stamps])
            dispatch(c.adamParameters, parameters, [master, parameterM, parameterV, network.parameterGradientBuffer])
        }
        commandBuffer.commit()
        last = commandBuffer
        lastUse[currentSlot] = commandBuffer
    }

    /// Tests only: runs the gather of `step` and scatters `featureGradient` (`batch * features`) into
    /// `latentGradient`, without the network or any update, and waits. Read the results from
    /// `network.featureBuffer`, `network.targetBuffer`, `sampleMips`, `sampleTexels` and `latentGradient`.
    func gatherAndScatterForTesting(step: Int, quantized: Bool, featureGradient: [Float]) throws {
        try waitIdle()
        encode(step, quantized: quantized, latentRate: 0, networkRate: 0, corr1: 1, corr2: 1, testFeatureGradient: featureGradient)
        try waitIdle()
    }

    func waitIdle() throws {
        last?.waitUntilCompleted()
        if let error = last?.error { throw error }
    }

    /// Mean weighted squared error of `step`'s batch (call after `waitIdle`).
    func loss(of step: Int) -> Double {
        Double(lossRing.contents().assumingMemoryBound(to: Float.self)[step % Self.ringSize]) / Double(base.batch)
    }

    /// Error sums since the last call (call after `waitIdle`): per mip (unweighted squared error, samples)
    /// and per output. Clears the accumulators.
    func takeErrorStatistics() -> (mipError: [Double], mipCount: [Int], outputError: [Double]) {
        let mips = Int(base.mips), outputs = Int(base.outputs)
        let e = mipError.contents().assumingMemoryBound(to: Float.self), c = mipCount.contents().assumingMemoryBound(to: UInt32.self)
        let o = outputErrorSum.contents().assumingMemoryBound(to: Float.self)
        let result = ((0..<mips).map { Double(e[$0]) }, (0..<mips).map { Int(c[$0]) }, (0..<outputs).map { Double(o[$0]) })
        memset(mipError.contents(), 0, mipError.length); memset(mipCount.contents(), 0, mipCount.length)
        memset(outputErrorSum.contents(), 0, outputErrorSum.length)
        return result
    }

    /// Replaces the mip draw distribution and the per-output loss weights (call after `waitIdle`).
    func setBalance(mipCDF cdf: [Float], outputWeights: [Float]) {
        cdf.withUnsafeBytes { mipCDF.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        outputWeights.withUnsafeBytes { network.weightBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    func parameters() -> [Float] {
        Array(UnsafeBufferPointer(start: master.contents().assumingMemoryBound(to: Float.self), count: Int(base.parameterCount)))
    }
}
