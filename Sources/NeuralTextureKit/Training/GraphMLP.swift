import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

public enum GPUTrainingError: LocalizedError {
    case unavailable, allocation
    public var errorDescription: String? {
        switch self {
        case .unavailable: "No Metal device is available; use the CPU backend."
        case .allocation: "Could not allocate GPU training buffers."
        }
    }
}

/// GPU backend: the forward pass, loss and automatic-differentiation backward pass of the network as
/// one MPSGraph, fed from and written to shared (unified-memory) buffers, so nothing is copied.
final class GraphMLP: MLPBackend {
    let shape: NetworkShape
    let batch: Int
    let features: UnsafeMutablePointer<Float>
    let targets: UnsafeMutablePointer<Float>
    let featureGradient: UnsafeMutablePointer<Float>

    let device: MTLDevice
    let queue: MTLCommandQueue
    private let graph = MPSGraph()
    let featureBuffer, targetBuffer, featureGradientBuffer, parameterBuffer, parameterGradientBuffer, weightBuffer, lossBuffer: MTLBuffer
    let sampleErrorBuffer, outputErrorBuffer: MTLBuffer
    private let xTensor, tTensor, pTensor, wTensor: MPSGraphTensor
    private let lossTensor, dxTensor, dpTensor, sampleErrorTensor, outputErrorTensor: MPSGraphTensor
    private let feeds: [MPSGraphTensor: MPSGraphTensorData]
    private let results: [MPSGraphTensor: MPSGraphTensorData]

    init(shape s: NetworkShape, batch B: Int, device: MTLDevice? = nil, queue: MTLCommandQueue? = nil) throws {
        guard let device = device ?? MTLCreateSystemDefaultDevice(), let queue = queue ?? device.makeCommandQueue() else {
            throw GPUTrainingError.unavailable
        }
        self.device = device; self.queue = queue; shape = s; batch = B
        func buffer(_ floats: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(floats, 1) * 4, options: .storageModeShared) else { throw GPUTrainingError.allocation }
            memset(b.contents(), 0, b.length)
            return b
        }
        featureBuffer = try buffer(B * s.features); targetBuffer = try buffer(B * s.outputs)
        featureGradientBuffer = try buffer(B * s.features)
        parameterBuffer = try buffer(s.parameterCount); parameterGradientBuffer = try buffer(s.parameterCount)
        weightBuffer = try buffer(s.outputs); lossBuffer = try buffer(1)
        sampleErrorBuffer = try buffer(B); outputErrorBuffer = try buffer(s.outputs)
        features = featureBuffer.contents().assumingMemoryBound(to: Float.self)
        targets = targetBuffer.contents().assumingMemoryBound(to: Float.self)
        featureGradient = featureGradientBuffer.contents().assumingMemoryBound(to: Float.self)

        let g = graph
        func dims(_ d: Int...) -> [NSNumber] { d.map { NSNumber(value: $0) } }
        xTensor = g.placeholder(shape: dims(B, s.features), dataType: .float32, name: "features")
        tTensor = g.placeholder(shape: dims(B, s.outputs), dataType: .float32, name: "targets")
        let parameterTensor = g.placeholder(shape: dims(s.parameterCount), dataType: .float32, name: "parameters")
        pTensor = parameterTensor
        wTensor = g.placeholder(shape: dims(s.outputs), dataType: .float32, name: "outputWeights")

        // Slice the flat parameters into the layer matrices so one gradient covers all of them.
        func slice(_ start: Int, _ count: Int, _ dims: [NSNumber]) -> MPSGraphTensor {
            let flat = g.sliceTensor(parameterTensor, dimension: 0, start: start, length: count, name: nil)
            return g.reshape(flat, shape: dims, name: nil)
        }
        var h = xTensor
        for (l, layer) in s.layers.enumerated() {
            let W = slice(s.weightOffset(l), layer.inputs * layer.outputs, dims(layer.inputs, layer.outputs))
            let b = slice(s.biasOffset(l), layer.outputs, dims(1, layer.outputs))
            h = g.addition(g.matrixMultiplication(primary: h, secondary: W, name: nil), b, name: nil)
            if l < 2 { h = g.multiplication(h, g.sigmoid(with: h, name: nil), name: nil) }
        }
        let error = g.subtraction(h, tTensor, name: nil)
        let weighted = g.multiplication(g.multiplication(error, error, name: nil), g.reshape(wTensor, shape: dims(1, s.outputs), name: nil), name: nil)
        let total = g.reductionSum(with: g.reshape(weighted, shape: dims(B * s.outputs), name: nil), axis: 0, name: "loss")
        let scaled = g.multiplication(total, g.constant(1 / Double(B), dataType: .float32), name: nil)
        let grads = g.gradients(of: scaled, with: [xTensor, pTensor], name: nil)
        lossTensor = total
        // Unweighted squared error per sample and per output, for the adaptive mip and channel balance.
        let squared = g.multiplication(error, error, name: nil)
        sampleErrorTensor = g.reshape(g.reductionSum(with: squared, axis: 1, name: nil), shape: dims(B), name: nil)
        outputErrorTensor = g.reshape(g.reductionSum(with: squared, axis: 0, name: nil), shape: dims(s.outputs), name: nil)
        dxTensor = grads[xTensor]!
        dpTensor = grads[pTensor]!

        func data(_ b: MTLBuffer, _ d: [NSNumber]) -> MPSGraphTensorData { MPSGraphTensorData(b, shape: d, dataType: .float32) }
        feeds = [xTensor: data(featureBuffer, dims(B, s.features)), tTensor: data(targetBuffer, dims(B, s.outputs)),
                 pTensor: data(parameterBuffer, dims(s.parameterCount)), wTensor: data(weightBuffer, dims(s.outputs))]
        results = [lossTensor: data(lossBuffer, dims(1)), dxTensor: data(featureGradientBuffer, dims(B, s.features)),
                   dpTensor: data(parameterGradientBuffer, dims(s.parameterCount)),
                   sampleErrorTensor: data(sampleErrorBuffer, dims(B)), outputErrorTensor: data(outputErrorBuffer, dims(s.outputs))]
    }

    /// Encodes the forward and backward pass into a command buffer shared with the training kernels.
    func encode(to commandBuffer: MPSCommandBuffer) {
        graph.encode(to: commandBuffer, feeds: feeds, targetOperations: nil, resultsDictionary: results, executionDescriptor: nil)
    }

    var deviceName: String { device.name }
    var sampleError: UnsafeMutablePointer<Float> { sampleErrorBuffer.contents().assumingMemoryBound(to: Float.self) }
    var outputError: [Double] {
        let p = outputErrorBuffer.contents().assumingMemoryBound(to: Float.self)
        return (0..<shape.outputs).map { Double(p[$0]) }
    }

    func run(parameters: [Float], outputWeights: [Float], parameterGradient: inout [Float]) throws -> Double {
        parameters.withUnsafeBytes { parameterBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        outputWeights.withUnsafeBytes { weightBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        graph.run(with: queue, feeds: feeds, targetOperations: nil, resultsDictionary: results)
        let dp = parameterGradientBuffer.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<shape.parameterCount { parameterGradient[i] += dp[i] }
        return Double(lossBuffer.contents().assumingMemoryBound(to: Float.self).pointee)
    }
}
