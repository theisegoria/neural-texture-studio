import Accelerate
import Foundation

/// Latent density: texels per latent cell for the fine (A) and coarse (B) grid of every mip.
public enum LatentDensity: String, CaseIterable, Codable, Sendable, Identifiable {
    /// 2 / 4: the quality operating point (about 3.3 bytes per texel for the whole material).
    case quality
    /// 4 / 8: about 0.8 bytes per texel; good for detail and secondary materials.
    case balanced
    /// 8 / 16: about 0.2 bytes per texel; distant or low-frequency materials.
    case compact

    public var id: String { rawValue }
    public var divisors: (a: Int, b: Int) {
        switch self {
        case .quality: (2, 4)
        case .balanced: (4, 8)
        case .compact: (8, 16)
        }
    }
    public var title: String {
        switch self {
        case .quality: "Quality"
        case .balanced: "Balanced"
        case .compact: "Compact"
        }
    }
    public var detail: String {
        let d = divisors
        return "\(d.a)/\(d.b) texels per latent"
    }
    public init?(divisors a: Int, _ b: Int) {
        guard let match = Self.allCases.first(where: { $0.divisors == (a, b) }) else { return nil }
        self = match
    }
}

/// A random-access neural texture (after Vaidyanathan et al. 2023, "Random-Access Neural Compression
/// of Material Textures"): per mip, two quantized latent grids (fine A, coarse B, 8 channels each)
/// feed one small MLP shared by every channel of the material.
///
/// Decoding texel (x, y) of mip m, with extent = size >> m:
///   u = (x + 0.5) / extent, v = (y + 0.5) / extent
///   for each grid G of the mip: g = (u * G.cells - 0.5, v * G.cells - 0.5), wrap-bilinear over the
///   dequantized cells (value = code / 255 * scale + offset)
///   features = [A(8), B(8), m / 16, sin 2πfx, cos 2πfx, sin 4πfx, cos 4πfx, sin 2πfy, cos 2πfy, sin 4πfy, cos 4πfy]
///   where (fx, fy) = fract(gA), the position inside the fine grid's cell
///   h1 = silu(features · W0 + b0), h2 = silu(h1 · W1 + b1), out = h2 · W2 + b2
public struct NeuralTextureModel: Sendable {
    public static let latentChannels = 8
    public static let featureCount = 2 * latentChannels + 1 + 8
    public static let minimumSize = 16

    public struct LatentGrid: Sendable, Hashable {
        public var cells: Int
        public var scale: [Float]
        public var offset: [Float]
        /// `cells * cells * 8` codes, cell-major (row-major cells), channel-minor.
        public var codes: [UInt8]

        @inline(__always) public func value(cell: Int, channel: Int) -> Float {
            Float(codes[cell * NeuralTextureModel.latentChannels + channel]) * (1 / 255) * scale[channel] + offset[channel]
        }
    }

    public struct Layer: Sendable, Hashable {
        public var inputs: Int
        public var outputs: Int
        /// Row-major `[inputs][outputs]` half-precision weights.
        public var weights: [Float16]
        public var biases: [Float]
    }

    public var name: String
    public var size: Int
    public var layout: ChannelLayout
    public var aDivisor: Int
    public var bDivisor: Int
    public var hiddenWidth: Int
    /// `[mip][0 = A, 1 = B]`.
    public var grids: [[LatentGrid]]
    public var layers: [Layer]

    public var mips: Int { grids.count }
    public var outputs: Int { layout.outputs }
    public var density: LatentDensity? { LatentDensity(divisors: aDivisor, bDivisor) }

    public static func mipCount(forSize size: Int) -> Int { max(1, size.trailingZeroBitCount - 3) }
    public static func cells(size: Int, mip: Int, divisor: Int) -> Int { max(1, (size >> mip) / divisor) }

    /// Bytes an engine keeps resident: latent codes, grid scale/offset and the network.
    public var payloadBytes: Int {
        var n = layers.reduce(0) { $0 + $1.weights.count * 2 + $1.biases.count * 4 }
        for mip in grids { for g in mip { n += g.codes.count + 64 } }
        return n
    }

    /// Bits per texel of mip 0 for the whole material (all channels), counting the full trained chain.
    public var bitsPerTexel: Double { Double(payloadBytes * 8) / Double(size * size) }

    /// True when every grid has its mip's own extent, as `.ntex` 1.x requires (false for a model
    /// trained with mip-pair sharing until `materializingSharedGrids()`).
    public var hasPerMipGrids: Bool {
        grids.enumerated().allSatisfy { m, pair in
            zip(pair, [aDivisor, bDivisor]).allSatisfy { $0.cells == Self.cells(size: size, mip: m, divisor: $1) }
        }
    }

    /// True when every odd mip samples the even mip's grids (a model trained with
    /// `TrainingSettings.mipPairSharing`). Such a model exports losslessly to a mip-paired `.ntexbc`;
    /// `.ntex` 1.x needs `materializingSharedGrids()`.
    public var sharesMipPairs: Bool {
        guard mips > 1 else { return false }
        return stride(from: 1, to: mips, by: 2).allSatisfy { m in
            grids[m] == grids[m - 1] && grids[m - 1][0].cells == Self.cells(size: size, mip: m - 1, divisor: aDivisor)
        }
    }

    /// The model with every shared (larger than its mip's extent) grid box-filtered down to the mip's
    /// own extent and requantized, so it can be stored as `.ntex` 1.x. This approximates the shared
    /// decode: the network was trained on the finer grid.
    public func materializingSharedGrids() -> NeuralTextureModel {
        var out = self
        for m in grids.indices {
            for (kind, divisor) in [aDivisor, bDivisor].enumerated() {
                let g = grids[m][kind], cells = Self.cells(size: size, mip: m, divisor: divisor)
                guard g.cells != cells, g.cells % cells == 0 else { continue }
                let f = g.cells / cells
                var values = [Float](repeating: 0, count: cells * cells * 8)
                for y in 0..<cells { for x in 0..<cells { for c in 0..<8 {
                    var sum: Float = 0
                    for dy in 0..<f { for dx in 0..<f { sum += g.value(cell: (y * f + dy) * g.cells + x * f + dx, channel: c) } }
                    values[(y * cells + x) * 8 + c] = sum / Float(f * f)
                } } }
                var lo = [Float](repeating: .greatestFiniteMagnitude, count: 8), scale = [Float](repeating: 0, count: 8)
                var hi = [Float](repeating: -.greatestFiniteMagnitude, count: 8)
                for (i, v) in values.enumerated() { lo[i % 8] = min(lo[i % 8], v); hi[i % 8] = max(hi[i % 8], v) }
                for c in 0..<8 { scale[c] = max(hi[c] - lo[c], 1e-8) }
                let codes = values.enumerated().map { i, v in Quantizer.code(v, lo: lo[i % 8], scale: scale[i % 8]) }
                out.grids[m][kind] = LatentGrid(cells: cells, scale: scale, offset: lo, codes: codes)
            }
        }
        return out
    }

    // MARK: Decoding

    /// Fills `out[0..<featureCount]` for one texel.
    @inline(__always)
    public func features(mip: Int, x: Int, y: Int, into out: UnsafeMutablePointer<Float>) {
        let extent = Float(size >> mip)
        let u = (Float(x) + 0.5) / extent, v = (Float(y) + 0.5) / extent
        var fx: Float = 0, fy: Float = 0
        for kind in 0..<2 {
            let g = grids[mip][kind]
            let gx = u * Float(g.cells) - 0.5, gy = v * Float(g.cells) - 0.5
            let fp = Footprint(cells: g.cells, gx: gx, gy: gy)
            if kind == 0 { fx = fp.fx; fy = fp.fy }
            for c in 0..<Self.latentChannels {
                var s: Float = 0
                for j in 0..<4 { s += fp.weight(j) * g.value(cell: fp.cell(j), channel: c) }
                out[kind * Self.latentChannels + c] = s
            }
        }
        Self.writeEncoding(mip: mip, fx: fx, fy: fy, into: out)
    }

    @inline(__always)
    static func writeEncoding(mip: Int, fx: Float, fy: Float, into out: UnsafeMutablePointer<Float>) {
        let tau = 2 * Float.pi
        out[16] = Float(mip) / 16
        out[17] = sin(tau * fx); out[18] = cos(tau * fx); out[19] = sin(2 * tau * fx); out[20] = cos(2 * tau * fx)
        out[21] = sin(tau * fy); out[22] = cos(tau * fy); out[23] = sin(2 * tau * fy); out[24] = cos(2 * tau * fy)
    }

    /// Decodes one texel (scalar reference path, the same arithmetic as the C and Metal decoders).
    public func decodeTexel(mip: Int, x: Int, y: Int) -> [Float] {
        var input = [Float](repeating: 0, count: max(Self.featureCount, hiddenWidth))
        input.withUnsafeMutableBufferPointer { features(mip: mip, x: x, y: y, into: $0.baseAddress!) }
        var current = Array(input.prefix(Self.featureCount))
        for (l, layer) in layers.enumerated() {
            var next = layer.biases
            for k in 0..<layer.inputs {
                let xk = current[k]
                for n in 0..<layer.outputs { next[n] += xk * Float(layer.weights[k * layer.outputs + n]) }
            }
            if l < layers.count - 1 { for n in 0..<next.count { next[n] = silu(next[n]) } }
            current = next
        }
        return current
    }

    /// Decodes a whole mip: `[(y * extent + x) * outputs + o]`, batched through BLAS and spread over cores.
    public func decodeMip(_ mip: Int) -> [Float] {
        let extent = size >> mip, count = extent * extent, o = outputs
        var result = [Float](repeating: 0, count: count * o)
        let weights = layers.map { $0.weights.map(Float.init) }
        let rowsPerChunk = 4096
        let chunks = (count + rowsPerChunk - 1) / rowsPerChunk
        result.withUnsafeMutableBufferPointer { dst in
            let dstBase = UncheckedSendable(dst.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                let begin = chunk * rowsPerChunk, rows = min(rowsPerChunk, count - begin)
                var a = [Float](repeating: 0, count: rows * Self.featureCount)
                a.withUnsafeMutableBufferPointer { ap in
                    for r in 0..<rows {
                        let i = begin + r
                        features(mip: mip, x: i % extent, y: i / extent, into: ap.baseAddress! + r * Self.featureCount)
                    }
                }
                var input = a, width = Self.featureCount
                for (l, layer) in layers.enumerated() {
                    var out = matmul(input, weights[l], rows: rows, inner: width, columns: layer.outputs)
                    addRowBias(&out, layer.biases)
                    if l < layers.count - 1 { siluInPlace(&out) }
                    input = out; width = layer.outputs
                }
                for k in 0..<rows * o { dstBase.value[begin * o + k] = input[k] }
            }
        }
        return result
    }

    /// Decoded values of one role for one mip as RGBA (single components replicated to grey).
    public func decodedRGBA(mip: Int, role: ChannelRole, decoded: [Float]? = nil) -> [Float] {
        guard let e = layout.entry(for: role) else { return [] }
        let values = decoded ?? decodeMip(mip)
        let extent = size >> mip
        return MaterialTarget.rgba(from: values, outputs: outputs, entry: e, count: extent * extent).map { min(max($0, 0), 1) }
    }
}

/// Wrap-around bilinear footprint of one latent grid.
struct Footprint {
    var cells: (Int, Int, Int, Int)
    var weights: (Float, Float, Float, Float)
    var fx: Float, fy: Float

    @inline(__always) init(cells n: Int, gx: Float, gy: Float) {
        let x0 = gx.rounded(.down), y0 = gy.rounded(.down)
        fx = gx - x0; fy = gy - y0
        let ix = Int(x0), iy = Int(y0)
        let xa = ((ix % n) + n) % n, xb = ((ix + 1) % n + n) % n
        let ya = ((iy % n) + n) % n, yb = ((iy + 1) % n + n) % n
        cells = (ya * n + xa, ya * n + xb, yb * n + xa, yb * n + xb)
        weights = ((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy)
    }
    @inline(__always) func cell(_ j: Int) -> Int {
        switch j { case 0: cells.0; case 1: cells.1; case 2: cells.2; default: cells.3 }
    }
    @inline(__always) func weight(_ j: Int) -> Float {
        switch j { case 0: weights.0; case 1: weights.1; case 2: weights.2; default: weights.3 }
    }
}

@inline(__always) func silu(_ x: Float) -> Float { x / (1 + exp(-x)) }

/// Row-major `[rows][inner] x [inner][columns]` (vDSP, AMX-backed on Apple silicon).
func matmul(_ a: [Float], _ b: [Float], rows: Int, inner: Int, columns: Int) -> [Float] {
    var c = [Float](repeating: 0, count: rows * columns)
    vDSP_mmul(a, 1, b, 1, &c, 1, vDSP_Length(rows), vDSP_Length(columns), vDSP_Length(inner))
    return c
}

func addRowBias(_ m: inout [Float], _ bias: [Float]) {
    let columns = bias.count
    m.withUnsafeMutableBufferPointer { p in
        for r in 0..<(p.count / columns) { for n in 0..<columns { p[r * columns + n] += bias[n] } }
    }
}

/// In-place SiLU over a buffer using vForce.
func siluInPlace(_ v: inout [Float]) {
    let n = v.count
    var negative = [Float](repeating: 0, count: n)
    vDSP.negative(v, result: &negative)
    var e = [Float](repeating: 0, count: n)
    vForce.exp(negative, result: &e)
    vDSP.add(1, e, result: &e)
    vDSP.divide(v, e, result: &v)
}

/// Lets a raw pointer cross into `concurrentPerform` where each iteration writes a disjoint range.
struct UncheckedSendable<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
