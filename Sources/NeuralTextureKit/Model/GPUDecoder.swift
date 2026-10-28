import Foundation
import Metal

/// Decodes models on the GPU with the shipped reference shader (`ntex_decode.metal`), compiled at
/// run time from the kit's resources, so the app always exercises the exact decoder it exports.
public final class GPUDecoder: @unchecked Sendable {
    public let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState

    /// Mirrors `NTEXGPUParams` / `ntex_gpu_params`.
    struct Params {
        var size: UInt32 = 0, mips: UInt32 = 0, hidden: UInt32 = 0, outputs: UInt32 = 0
        var weightOffset: (UInt32, UInt32, UInt32) = (0, 0, 0)
        var biasOffset: (UInt32, UInt32, UInt32) = (0, 0, 0)
        var pad: (UInt32, UInt32) = (0, 0)
        var gridOffset = [UInt32](repeating: 0, count: 32)
    }

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let device, let queue = device.makeCommandQueue() else { throw GPUTrainingError.unavailable }
        self.device = device; self.queue = queue
        let library = try device.makeLibrary(source: try ReferenceDecoder.source("ntex_decode.metal"), options: nil)
        guard let function = library.makeFunction(name: "ntex_decode_mip") else { throw CocoaError(.featureUnsupported) }
        pipeline = try device.makeComputePipelineState(function: function)
    }

    /// Byte offsets of the layers and grids inside the encoded file (the same walk as `ntex_parse`).
    static func params(for model: NeuralTextureModel) -> [UInt32] {
        var at = NTEXFormat.headerBytes + 4 * model.layout.entries.count
        at = pad4(at + Array(model.name.utf8.prefix(1024)).count)
        var words = [UInt32](repeating: 0, count: 12 + 32)
        words[0] = UInt32(model.size); words[1] = UInt32(model.mips); words[2] = UInt32(model.hiddenWidth); words[3] = UInt32(model.outputs)
        for (l, layer) in model.layers.enumerated() {
            words[4 + l] = UInt32(at); at = pad4(at + layer.weights.count * 2)
            words[7 + l] = UInt32(at); at += layer.biases.count * 4
        }
        for m in 0..<model.mips {
            for kind in 0..<2 {
                words[12 + m * 2 + kind] = UInt32(at)
                at = pad4(at + 68 + model.grids[m][kind].codes.count)
            }
        }
        return words
    }

    static func pad4(_ n: Int) -> Int { (n + 3) & ~3 }

    /// Decodes every trained mip of `model`: `[mip][(y * extent + x) * outputs + o]`.
    public func decodeAll(_ model: NeuralTextureModel) throws -> [[Float]] {
        guard model.outputs <= 32, model.hiddenWidth <= 64 else { throw CocoaError(.featureUnsupported) }
        let file = NTEXFormat.encode(model)
        var params = Self.params(for: model)
        guard let fileBuffer = file.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared) }),
              let command = queue.makeCommandBuffer() else { throw GPUTrainingError.allocation }
        var outputs: [MTLBuffer] = []
        for mip in 0..<model.mips {
            let extent = model.size >> mip
            guard let out = device.makeBuffer(length: extent * extent * model.outputs * 4, options: .storageModeShared),
                  let encoder = command.makeComputeCommandEncoder() else { throw GPUTrainingError.allocation }
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(fileBuffer, offset: 0, index: 0)
            encoder.setBytes(&params, length: params.count * 4, index: 1)
            var m = UInt32(mip)
            encoder.setBytes(&m, length: 4, index: 2)
            encoder.setBuffer(out, offset: 0, index: 3)
            let width = pipeline.threadExecutionWidth, height = max(1, pipeline.maxTotalThreadsPerThreadgroup / width)
            encoder.dispatchThreads(MTLSize(width: extent, height: extent, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(width, extent), height: min(height, extent), depth: 1))
            encoder.endEncoding()
            outputs.append(out)
        }
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        return outputs.enumerated().map { mip, buffer in
            let count = (model.size >> mip) * (model.size >> mip) * model.outputs
            return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count))
        }
    }
}
