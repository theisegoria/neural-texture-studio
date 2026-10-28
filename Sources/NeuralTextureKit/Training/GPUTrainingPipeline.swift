import Foundation
import Metal
import MetalPerformanceShaders

/// Runs whole training steps on the GPU: the texel gather, the network (an MPSGraph), the latent
/// scatter and both Adam updates are encoded into one command buffer per step, and steps are queued
/// back to back. The CPU only waits when it reports progress, refreshes quantization ranges or exports.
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
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let prepare, gather, scatter, adamLatents, adamParameters, accumulate: MTLComputePipelineState
    let latents, latentM, latentV, latentGradient, stamps: MTLBuffer
    let rangeLo, rangeScale: MTLBuffer
    private let grids, mipCDF, texels, texelOffsets, cornerCells, cornerWeights: MTLBuffer
    let master: MTLBuffer
    private let parameterM, parameterV, isWeight, lossRing: MTLBuffer
    private let sampleMips, mipError, mipCount, outputErrorSum: MTLBuffer
    private var base = StepConstants()
    private var last: MTLCommandBuffer?
    private static let ringSize = 256

    var deviceName: String { device.name }

    struct Setup {
        var shape: NetworkShape
        var batch: Int
        var size: Int
        var latents: UnsafeBufferPointer<Float>
        var cellCount: Int
        var grids: [(first: Int, cells: Int)]
        var mipCDF: [Float]
        var texels: UnsafeBufferPointer<Float>
        var texelOffsets: [Int]
        var parameters: [Float]
        var outputWeights: [Float]
        var seed: UInt64
    }

    init(_ s: Setup) throws {
        network = try GraphMLP(shape: s.shape, batch: s.batch)
        device = network.device
        queue = network.queue
        let dev = network.device
        let library = try dev.makeLibrary(source: try Self.source(), options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw CocoaError(.featureUnsupported) }
            return try dev.makeComputePipelineState(function: f)
        }
        prepare = try pipeline("ntex_prepare_parameters"); gather = try pipeline("ntex_gather")
        scatter = try pipeline("ntex_scatter"); adamLatents = try pipeline("ntex_adam_latents")
        adamParameters = try pipeline("ntex_adam_parameters"); accumulate = try pipeline("ntex_accumulate_errors")

        func buffer(bytes: Int) throws -> MTLBuffer {
            guard let b = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else { throw GPUTrainingError.allocation }
            memset(b.contents(), 0, b.length)
            return b
        }
        func buffer<T>(_ values: UnsafeBufferPointer<T>) throws -> MTLBuffer {
            let b = try buffer(bytes: values.count * MemoryLayout<T>.stride)
            if let p = values.baseAddress { b.contents().copyMemory(from: p, byteCount: values.count * MemoryLayout<T>.stride) }
            return b
        }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer { try values.withUnsafeBufferPointer { try buffer($0) } }

        let latentBytes = s.latents.count * 4
        latents = try buffer(s.latents)
        latentM = try buffer(bytes: latentBytes); latentV = try buffer(bytes: latentBytes); latentGradient = try buffer(bytes: latentBytes)
        stamps = try buffer(bytes: s.cellCount * 4)
        rangeLo = try buffer(bytes: s.grids.count * 32)
        rangeScale = try buffer([Float](repeating: 1, count: s.grids.count * 8))
        grids = try buffer(s.grids.flatMap { [UInt32($0.first), UInt32($0.cells)] })
        mipCDF = try buffer(s.mipCDF)
        texels = try buffer(s.texels)
        texelOffsets = try buffer(s.texelOffsets.map { UInt32($0) })
        cornerCells = try buffer(bytes: s.batch * 8 * 4); cornerWeights = try buffer(bytes: s.batch * 8 * 4)
        master = try buffer(s.parameters)
        parameterM = try buffer(bytes: s.parameters.count * 4); parameterV = try buffer(bytes: s.parameters.count * 4)
        var mask = [UInt8](repeating: 0, count: s.parameters.count)
        for l in 0..<3 { for i in s.shape.weightOffset(l)..<s.shape.biasOffset(l) { mask[i] = 1 } }
        isWeight = try buffer(mask)
        lossRing = try buffer(bytes: Self.ringSize * 4)
        sampleMips = try buffer(bytes: s.batch * 4)
        mipError = try buffer(bytes: s.mipCDF.count * 4); mipCount = try buffer(bytes: s.mipCDF.count * 4)
        outputErrorSum = try buffer(bytes: s.shape.outputs * 4)
        s.outputWeights.withUnsafeBytes { network.weightBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }

        base.batch = UInt32(s.batch); base.features = UInt32(s.shape.features); base.outputs = UInt32(s.shape.outputs)
        base.mips = UInt32(s.mipCDF.count); base.size = UInt32(s.size); base.cellCount = UInt32(s.cellCount)
        base.parameterCount = UInt32(s.parameters.count)
        base.seed = SIMD2(UInt32(truncatingIfNeeded: s.seed), UInt32(truncatingIfNeeded: s.seed >> 32))
    }

    static func source() throws -> String {
        guard let url = Bundle.module.url(forResource: "ntex_train", withExtension: "metal", subdirectory: "Training") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// Queues one step. Rates are the already-scheduled values; corr1/corr2 are Adam's bias corrections.
    func encodeStep(_ step: Int, quantized: Bool, latentRate: Float, networkRate: Float, corr1: Float, corr2: Float) {
        var k = base
        k.quantized = quantized ? 1 : 0
        k.stamp = UInt32(truncatingIfNeeded: step + 1)
        k.stepSeed = SIMD2(UInt32(truncatingIfNeeded: step), 0)
        k.latentRate = latentRate; k.networkRate = networkRate; k.corr1 = corr1; k.corr2 = corr2
        let commandBuffer = MPSCommandBuffer(from: queue)
        let batch = Int(k.batch), parameters = Int(k.parameterCount)

        func dispatch(_ state: MTLComputePipelineState, _ threads: Int, _ buffers: [MTLBuffer]) {
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
            encoder.setComputePipelineState(state)
            encoder.setBytes(&k, length: MemoryLayout<StepConstants>.stride, index: 0)
            for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            let width = min(state.maxTotalThreadsPerThreadgroup, 256)
            encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            encoder.endEncoding()
        }

        dispatch(prepare, parameters, [master, isWeight, network.parameterBuffer])
        dispatch(gather, batch, [latents, rangeLo, rangeScale, grids, mipCDF, texels, texelOffsets,
                                 network.featureBuffer, network.targetBuffer, cornerCells, cornerWeights, sampleMips])
        network.encode(to: commandBuffer)
        if let blit = commandBuffer.makeBlitCommandEncoder() {
            blit.copy(from: network.lossBuffer, sourceOffset: 0, to: lossRing, destinationOffset: (step % Self.ringSize) * 4, size: 4)
            blit.endEncoding()
        }
        dispatch(accumulate, max(batch, Int(k.outputs)), [network.sampleErrorBuffer, sampleMips, network.outputErrorBuffer,
                                                         mipError, mipCount, outputErrorSum])
        dispatch(scatter, batch * 8, [network.featureGradientBuffer, cornerCells, cornerWeights, latentGradient, stamps])
        dispatch(adamLatents, Int(k.cellCount), [latents, latentM, latentV, latentGradient, stamps])
        dispatch(adamParameters, parameters, [master, parameterM, parameterV, network.parameterGradientBuffer])
        commandBuffer.commit()
        last = commandBuffer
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
