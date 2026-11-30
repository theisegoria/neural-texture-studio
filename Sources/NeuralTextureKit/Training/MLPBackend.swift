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

/// CPU backend: vDSP matrix products (AMX-backed) and vForce activations. Deterministic: the
/// element- and row-wise passes run in parallel chunks, but every value is computed exactly as in a
/// serial loop and every sum keeps its serial order, so the result does not depend on core count.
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
        var a1 = z1; siluInPlace(&a1, rows: B, width: s.hidden)
        var z2 = matmul(a1, w[1], rows: B, inner: s.hidden, columns: s.hidden); addRowBias(&z2, b[1])
        var a2 = z2; siluInPlace(&a2, rows: B, width: s.hidden)
        var y = matmul(a2, w[2], rows: B, inner: s.hidden, columns: s.outputs); addRowBias(&y, b[2])
        // dL/dy = 2 w (y - t) / B. Rows in parallel; the loss and per-output sums keep row order.
        let O = s.outputs
        var dy = [Float](repeating: 0, count: B * O)
        var rowLosses = [Float](repeating: 0, count: B)
        var perOutput = [Double](repeating: 0, count: O)
        let invB = 1 / Float(B)
        y.withUnsafeBufferPointer { yp in
            outputWeights.withUnsafeBufferPointer { wp in
                dy.withUnsafeMutableBufferPointer { dp in
                    rowLosses.withUnsafeMutableBufferPointer { lp in
                        perOutput.withUnsafeMutableBufferPointer { pp in
                            let yv = UncheckedSendable(yp.baseAddress!), wv = UncheckedSendable(wp.baseAddress!)
                            let dv = UncheckedSendable(dp.baseAddress!), lv = UncheckedSendable(lp.baseAddress!)
                            let tv = UncheckedSendable(targets), ev = UncheckedSendable(sampleError)
                            forEachChunk(B, grain: 512) { rows in
                                for r in rows {
                                    var rowLoss: Float = 0, rowError: Float = 0
                                    for o in 0..<O {
                                        let i = r * O + o, e = yv.value[i] - tv.value[i]
                                        rowLoss += wv.value[o] * e * e
                                        rowError += e * e
                                        dv.value[i] = 2 * wv.value[o] * e * invB
                                    }
                                    lv.value[r] = rowLoss
                                    ev.value[r] = rowError
                                }
                            }
                            let pv = UncheckedSendable(pp.baseAddress!)
                            DispatchQueue.concurrentPerform(iterations: O) { o in
                                var sum = 0.0
                                for r in 0..<B { let i = r * O + o, e = yv.value[i] - tv.value[i]; sum += Double(e * e) }
                                pv.value[o] = sum
                            }
                        }
                    }
                }
            }
        }
        var loss = 0.0
        for r in 0..<B { loss += Double(rowLosses[r]) }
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

/// Column sums in row order (pointer loop so the compiler vectorizes across columns; same sums).
func columnSums(_ m: [Float], rows: Int, columns: Int) -> [Float] {
    var sums = [Float](repeating: 0, count: columns)
    m.withUnsafeBufferPointer { mp in
        sums.withUnsafeMutableBufferPointer { sp in
            let src = mp.baseAddress!, dst = sp.baseAddress!
            for r in 0..<rows { let row = src + r * columns; for c in 0..<columns { dst[c] += row[c] } }
        }
    }
    return sums
}

func accumulate(_ g: inout [Float], at offset: Int, _ values: [Float]) {
    for i in 0..<values.count { g[offset + i] += values[i] }
}

/// d *= silu'(z) = s (1 + z (1 - s)), s = sigmoid(z). Element-wise, in parallel chunks.
func multiplySiluDerivative(_ d: inout [Float], _ z: [Float]) {
    let n = d.count
    d.withUnsafeMutableBufferPointer { dp in
        z.withUnsafeBufferPointer { zp in
            let dv = UncheckedSendable(dp.baseAddress!), zv = UncheckedSendable(zp.baseAddress!)
            forEachChunk(n, grain: 16_384) { range in
                for i in range {
                    let zi = zv.value[i], s = 1 / (1 + exp(-zi))
                    dv.value[i] *= s * (1 + zi * (1 - s))
                }
            }
        }
    }
}

/// In-place SiLU over `rows` rows of `width`, the same vDSP/vForce sequence as `siluInPlace(_:)` run on
/// row chunks in parallel. Chunks start on whole rows (a multiple of the 32- or 64-wide hidden layer),
/// so each element goes through the same code path as in one whole-buffer call.
func siluInPlace(_ v: inout [Float], rows: Int, width: Int) {
    v.withUnsafeMutableBufferPointer { vp in
        let base = UncheckedSendable(vp.baseAddress!)
        forEachChunk(rows, grain: 512) { range in
            let n = range.count * width
            var x = UnsafeMutableBufferPointer(start: base.value + range.lowerBound * width, count: n)
            let scratch = UnsafeMutableBufferPointer<Float>.allocate(capacity: n)
            defer { scratch.deallocate() }
            var e = scratch
            vDSP.negative(x, result: &e)
            vForce.exp(e, result: &e)
            vDSP.add(1, e, result: &e)
            vDSP.divide(x, e, result: &x)
        }
    }
}

/// Runs `body` over contiguous sub-ranges of `0..<count`, in parallel when there is enough work. Only
/// for index-independent work, so the split never changes a result.
func forEachChunk(_ count: Int, grain: Int, _ body: @Sendable (Range<Int>) -> Void) {
    let chunks = min(32, count / max(grain, 1))
    guard chunks > 1 else { if count > 0 { body(0..<count) }; return }
    DispatchQueue.concurrentPerform(iterations: chunks) { c in body(count * c / chunks..<count * (c + 1) / chunks) }
}
