import Accelerate
import Foundation

/// Shape and flat parameter layout of the decoder network: for each layer, W `[inputs][outputs]`
/// row-major followed by b `[outputs]`.
public struct NetworkShape: Sendable, Hashable {
    public var features: Int
    public var hidden: Int
    public var outputs: Int

    public var layers: [(inputs: Int, outputs: Int)] { [(features, hidden), (hidden, hidden), (hidden, outputs)] }
    public var parameterCount: Int { layers.reduce(0) { $0 + $1.inputs * $1.outputs + $1.outputs } }
    public func weightOffset(_ l: Int) -> Int { layers.prefix(l).reduce(0) { $0 + $1.inputs * $1.outputs + $1.outputs } }
    public func biasOffset(_ l: Int) -> Int { weightOffset(l) + layers[l].inputs * layers[l].outputs }
}

/// Runs the network forward and backward over one batch.
///
/// Inputs (row-major): `features [batch][features]`, `targets [batch][outputs]`, the per-output loss
/// weights and the flat parameters. The loss is `sum(w_o * (y - t)^2) / batch`. Writes the parameter
/// gradient and `featureGradient [batch][features]`, and returns the summed (unnormalized) weighted error.
protocol MLPBackend: AnyObject {
    var shape: NetworkShape { get }
    var batch: Int { get }
    /// Shared CPU-visible staging the trainer fills before `run`.
    var features: UnsafeMutablePointer<Float> { get }
    var targets: UnsafeMutablePointer<Float> { get }
    /// Valid after `run`.
    var featureGradient: UnsafeMutablePointer<Float> { get }
    /// Valid after `run`: each sample's unweighted squared error summed over outputs, and each output's
    /// unweighted squared error summed over the batch (they drive the adaptive mip and channel balance).
    var sampleError: UnsafeMutablePointer<Float> { get }
    var outputError: [Double] { get }
    func run(parameters: [Float], outputWeights: [Float], parameterGradient: inout [Float]) throws -> Double
}

/// CPU backend: vDSP matrix products (AMX-backed) and vForce activations. Deterministic.
final class AccelerateMLP: MLPBackend {
    let shape: NetworkShape
    let batch: Int
    let features: UnsafeMutablePointer<Float>
    let targets: UnsafeMutablePointer<Float>
    let featureGradient: UnsafeMutablePointer<Float>
    let sampleError: UnsafeMutablePointer<Float>
    private(set) var outputError: [Double] = []

    init(shape: NetworkShape, batch: Int) {
        self.shape = shape; self.batch = batch
        features = .allocate(capacity: batch * shape.features); features.initialize(repeating: 0, count: batch * shape.features)
        targets = .allocate(capacity: batch * shape.outputs); targets.initialize(repeating: 0, count: batch * shape.outputs)
        featureGradient = .allocate(capacity: batch * shape.features); featureGradient.initialize(repeating: 0, count: batch * shape.features)
        sampleError = .allocate(capacity: batch); sampleError.initialize(repeating: 0, count: batch)
    }
    deinit { features.deallocate(); targets.deallocate(); featureGradient.deallocate(); sampleError.deallocate() }

    func run(parameters p: [Float], outputWeights: [Float], parameterGradient g: inout [Float]) throws -> Double {
        let B = batch, s = shape
        let x0 = Array(UnsafeBufferPointer(start: features, count: B * s.features))
        let w = (0..<3).map { l in Array(p[s.weightOffset(l)..<s.biasOffset(l)]) }
        let b = (0..<3).map { l in Array(p[s.biasOffset(l)..<s.biasOffset(l) + s.layers[l].outputs]) }
        // Forward.
        var z1 = matmul(x0, w[0], rows: B, inner: s.features, columns: s.hidden); addRowBias(&z1, b[0])
        var a1 = z1; siluInPlace(&a1)
        var z2 = matmul(a1, w[1], rows: B, inner: s.hidden, columns: s.hidden); addRowBias(&z2, b[1])
        var a2 = z2; siluInPlace(&a2)
        var y = matmul(a2, w[2], rows: B, inner: s.hidden, columns: s.outputs); addRowBias(&y, b[2])
        // dL/dy = 2 w (y - t) / B.
        var loss = 0.0
        var dy = [Float](repeating: 0, count: B * s.outputs)
        let invB = 1 / Float(B)
        var perOutput = [Double](repeating: 0, count: s.outputs)
        for r in 0..<B {
            var rowLoss: Float = 0, rowError: Float = 0
            for o in 0..<s.outputs {
                let i = r * s.outputs + o, e = y[i] - targets[i]
                rowLoss += outputWeights[o] * e * e
                rowError += e * e
                perOutput[o] += Double(e * e)
                dy[i] = 2 * outputWeights[o] * e * invB
            }
            loss += Double(rowLoss)
            sampleError[r] = rowError
        }
        outputError = perOutput
        // Backward.
        accumulate(&g, at: s.weightOffset(2), transposedProduct(a2, dy, rows: B, left: s.hidden, right: s.outputs))
        accumulate(&g, at: s.biasOffset(2), columnSums(dy, rows: B, columns: s.outputs))
        var d2 = matmul(dy, transpose(w[2], rows: s.hidden, columns: s.outputs), rows: B, inner: s.outputs, columns: s.hidden)
        multiplySiluDerivative(&d2, z2)
        accumulate(&g, at: s.weightOffset(1), transposedProduct(a1, d2, rows: B, left: s.hidden, right: s.hidden))
        accumulate(&g, at: s.biasOffset(1), columnSums(d2, rows: B, columns: s.hidden))
        var d1 = matmul(d2, transpose(w[1], rows: s.hidden, columns: s.hidden), rows: B, inner: s.hidden, columns: s.hidden)
        multiplySiluDerivative(&d1, z1)
        accumulate(&g, at: s.weightOffset(0), transposedProduct(x0, d1, rows: B, left: s.features, right: s.hidden))
        accumulate(&g, at: s.biasOffset(0), columnSums(d1, rows: B, columns: s.hidden))
        let dx = matmul(d1, transpose(w[0], rows: s.features, columns: s.hidden), rows: B, inner: s.hidden, columns: s.features)
        dx.withUnsafeBufferPointer { featureGradient.update(from: $0.baseAddress!, count: dx.count) }
        return loss
    }
}

func transpose(_ m: [Float], rows: Int, columns: Int) -> [Float] {
    var t = [Float](repeating: 0, count: m.count)
    vDSP_mtrans(m, 1, &t, 1, vDSP_Length(columns), vDSP_Length(rows))
    return t
}

/// `aᵀ · b` for row-major `a [rows][left]`, `b [rows][right]`.
func transposedProduct(_ a: [Float], _ b: [Float], rows: Int, left: Int, right: Int) -> [Float] {
    matmul(transpose(a, rows: rows, columns: left), b, rows: left, inner: rows, columns: right)
}

func columnSums(_ m: [Float], rows: Int, columns: Int) -> [Float] {
    var sums = [Float](repeating: 0, count: columns)
    for r in 0..<rows { for c in 0..<columns { sums[c] += m[r * columns + c] } }
    return sums
}

func accumulate(_ g: inout [Float], at offset: Int, _ values: [Float]) {
    for i in 0..<values.count { g[offset + i] += values[i] }
}

/// d *= silu'(z) = s (1 + z (1 - s)), s = sigmoid(z).
func multiplySiluDerivative(_ d: inout [Float], _ z: [Float]) {
    for i in 0..<d.count {
        let s = 1 / (1 + exp(-z[i]))
        d[i] *= s * (1 + z[i] * (1 - s))
    }
}
