import Foundation

/// Settings for converting a trained `.ntex` model into a block-latent (`.ntexbc`) model.
public struct BlockLatentSettings: Codable, Sendable, Hashable {
    public var codec: LatentCodec = .bc5
    /// Width of the decoder's single hidden layer.
    public var hiddenWidth: Int = 64
    public var steps: Int = 3000
    public var batch: Int = 8192
    public var seed: UInt64 = 1
    /// Fraction of the steps that fine-tune the latents and the new decoder together; the rest fit the
    /// decoder alone to the block-compressed latents.
    public var jointFraction: Float = 0.6
    public var networkRate: Float = 0.003
    /// Adam rate of the latents in unorm units (1 = the grid's full 8-bit range).
    public var latentRate: Float = 0.004
    /// Mip draw probability is proportional to texels^mipBalance (at least 2% per mip), as in training.
    public var mipBalance: Float = 0.5
    public init() {}
}

public struct BlockLatentExport: Sendable {
    public var model: BlockLatentModel
    /// Quality of the exported model against the material (every mip).
    public var report: QualityReport
}

/// Converts a trained `.ntex` model into a `.ntexbc` block-latent model, on the CPU, deterministically:
///
/// 1. The 8-bit latent grids become unorm latent textures (same scale and offset per grid and channel).
/// 2. Joint stage: the latents and a new one-hidden-layer decoder are fitted to the material together.
/// 3. The latents are rounded to 8 bits and block-compressed with the chosen codec, then decoded back
///    exactly as a GPU texture unit decodes them.
/// 4. Decoder stage: the decoder alone is fitted to the compressed latents, with half-precision weights
///    (straight-through), so the exported file decodes like the fitted model.
public enum BlockLatentExporter {
    public static func export(_ source: NeuralTextureModel, target: MaterialTarget, settings: BlockLatentSettings = .init(),
                              progress: (Double) -> Bool = { _ in true }) throws -> BlockLatentExport {
        guard source.size == target.size, source.layout == target.layout else {
            throw TrainingError.invalidTarget("the material does not match the model (size or channels differ)")
        }
        guard settings.steps > 0, settings.batch > 0, (1...256).contains(settings.hiddenWidth) else {
            throw TrainingError.invalidTarget("steps, batch and the hidden width must be positive")
        }
        let fitter = BlockLatentFitter(source: source, target: target, settings: settings)
        let jointSteps = Int((Float(settings.steps) * min(max(settings.jointFraction, 0), 1)).rounded())
        for step in 0..<settings.steps {
            if step == jointSteps { fitter.compressLatents() }
            fitter.step(step, frozen: step >= jointSteps)
            if step % 50 == 49, !progress(Double(step + 1) / Double(settings.steps)) { throw TrainingError.cancelled }
        }
        if jointSteps >= settings.steps { fitter.compressLatents() }
        let model = fitter.makeModel()
        return BlockLatentExport(model: model, report: QualityReport.measure(decoded: model.decodeChain(), against: target.mipChain()))
    }
}

/// The fitting state (latents in unorm units, the one-hidden-layer network, Adam moments).
final class BlockLatentFitter {
    let settings: BlockLatentSettings
    let source: NeuralTextureModel
    let mips: [MaterialTarget]
    let size: Int, outputs: Int, hidden: Int
    static let features = NeuralTextureModel.featureCount
    /// Per (mip, kind): first cell and extent.
    let grids: [(first: Int, cells: Int)]
    /// True when the source shares mip-pair grids (the export then stores only the even mips' levels).
    let paired: Bool
    var scale: [Float], offset: [Float]          // per grid, 8 channels
    var latents: [Float]                         // cells * 8, unorm
    var latentM: [Float], latentV: [Float], latentG: [Float]
    var stamp: [Int32]
    var levels: [[[UInt8]]] = []                 // [texture][mip], filled by compressLatents
    var w0: [Float], b0: [Float], w1: [Float], b1: [Float]
    var adam: [[Float]]                          // m and v for w0, b0, w1, b1
    let texels: [Float], texelOffsets: [Int], mipCDF: [Float]

    init(source: NeuralTextureModel, target: MaterialTarget, settings: BlockLatentSettings) {
        self.settings = settings; self.source = source
        mips = target.mipChain(); size = target.size; outputs = target.outputs; hidden = settings.hiddenWidth
        var table: [(Int, Int)] = [], cursor = 0
        var lat: [Float] = [], sc: [Float] = [], off: [Float] = []
        // A mip-paired source keeps its sharing: odd mips alias the even mip's latents (and its range).
        paired = source.sharesMipPairs
        for (m, mip) in source.grids.enumerated() {
            for (kind, g) in mip.enumerated() {
                sc += g.scale; off += g.offset
                if paired && m % 2 == 1 { table.append(table[(m - 1) * 2 + kind]); continue }
                table.append((cursor, g.cells)); cursor += g.cells * g.cells
                lat += g.codes.map { Float($0) / 255 }
            }
        }
        grids = table; latents = lat; scale = sc; offset = off
        latentM = [Float](repeating: 0, count: lat.count); latentV = latentM; latentG = latentM
        stamp = [Int32](repeating: -1, count: cursor)
        var rng = SplitMix64(seed: settings.seed ^ 0x6E74_6263_6669_7400)
        let F = Self.features, H = settings.hiddenWidth, O = target.outputs
        w0 = (0..<F * H).map { _ in (2 * rng.uniform() - 1) / Float(F).squareRoot() }
        w1 = (0..<H * O).map { _ in (2 * rng.uniform() - 1) / Float(H).squareRoot() }
        b0 = [Float](repeating: 0, count: H); b1 = [Float](repeating: 0, count: O)
        adam = [w0, w0, b0, b0, w1, w1, b1, b1].map { [Float](repeating: 0, count: $0.count) }
        var flat: [Float] = [], offsets: [Int] = []
        for level in mips { offsets.append(flat.count); flat += level.texels }
        texels = flat; texelOffsets = offsets
        var p = mips.map { pow(Double($0.size * $0.size), Double(settings.mipBalance)) }
        let sum = p.reduce(0, +)
        p = p.map { max($0 / sum, 0.02) }
        let total = p.reduce(0, +)
        var acc = 0.0
        var cdf = p.map { acc += $0 / total; return Float(acc) }
        cdf[cdf.count - 1] = 1
        mipCDF = cdf
    }

    /// Rounds the latents to 8 bits, encodes them with the codec and replaces them with the decoded values.
    func compressLatents() {
        let codec = settings.codec, perGrid = codec.texturesPerGrid
        levels = Array(repeating: [], count: 2 * perGrid)
        for (gi, g) in grids.enumerated() where !(paired && (gi / 2) % 2 == 1) {
            let bytes = (0..<g.cells * g.cells * 8).map { UInt8(min(max((latents[g.first * 8 + $0] * 255).rounded(), 0), 255)) }
            let encoded = BlockLatentModel.encodeGrid(bytes, cells: g.cells, codec: codec)
            let kind = gi % 2, cpt = codec.channelsPerTexture
            for (t, level) in encoded.enumerated() {
                levels[kind * perGrid + t].append(level)
                let values = BlockLatentModel.decodeLevel(level, codec: codec, extent: g.cells)
                for i in 0..<g.cells * g.cells { for c in 0..<cpt { latents[(g.first + i) * 8 + t * cpt + c] = values[i * cpt + c] } }
            }
        }
    }

    func step(_ step: Int, frozen: Bool) {
        let B = settings.batch, F = Self.features, H = hidden, O = outputs
        let progress = Float(step) / Float(settings.steps)
        let cosine = 0.5 * (1 + cos(Float.pi * progress))
        // Gather: features, corner cells and weights, targets. Per-chunk random streams keep it deterministic.
        var x = [Float](repeating: 0, count: B * F), t = [Float](repeating: 0, count: B * O)
        var cornerCell = [Int32](repeating: 0, count: B * 8), cornerWeight = [Float](repeating: 0, count: B * 8)
        var sampleMip = [Int32](repeating: 0, count: B)
        let chunks = 16, seed = settings.seed, mipCount = mips.count, size = self.size
        x.withUnsafeMutableBufferPointer { xp in t.withUnsafeMutableBufferPointer { tp in
        cornerCell.withUnsafeMutableBufferPointer { cp in cornerWeight.withUnsafeMutableBufferPointer { wp in
        sampleMip.withUnsafeMutableBufferPointer { mp in
        latents.withUnsafeBufferPointer { lp in scale.withUnsafeBufferPointer { sp in offset.withUnsafeBufferPointer { op in
        texels.withUnsafeBufferPointer { texp in mipCDF.withUnsafeBufferPointer { cdfp in
            let xs = UncheckedSendable(xp.baseAddress!), ts = UncheckedSendable(tp.baseAddress!)
            let cs = UncheckedSendable(cp.baseAddress!), ws = UncheckedSendable(wp.baseAddress!), ms = UncheckedSendable(mp.baseAddress!)
            let ls = UncheckedSendable(lp.baseAddress!), ss = UncheckedSendable(sp.baseAddress!), os = UncheckedSendable(op.baseAddress!)
            let tex = UncheckedSendable(texp.baseAddress!), cdf = UncheckedSendable(cdfp.baseAddress!)
            let table = UncheckedSendable(grids), texOffsets = UncheckedSendable(texelOffsets)
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                var rng = SplitMix64(seed: seed &* 0xD1B5_4A32_D192_ED03 &+ (UInt64(step) << 20) &+ UInt64(chunk))
                for s in B * chunk / chunks..<B * (chunk + 1) / chunks {
                    let r = rng.uniform()
                    var mip = 0
                    while mip + 1 < mipCount && r >= cdf.value[mip] { mip += 1 }
                    ms.value[s] = Int32(mip)
                    let extent = size >> mip
                    let px = rng.below(extent), py = rng.below(extent)
                    let u = (Float(px) + 0.5) / Float(extent), v = (Float(py) + 0.5) / Float(extent)
                    let row = xs.value + s * F
                    var fx: Float = 0, fy: Float = 0
                    for kind in 0..<2 {
                        let gi = mip * 2 + kind, g = table.value[gi]
                        let fp = Footprint(cells: g.cells, gx: u * Float(g.cells) - 0.5, gy: v * Float(g.cells) - 0.5)
                        if kind == 0 { fx = fp.fx; fy = fp.fy }
                        for j in 0..<4 { cs.value[s * 8 + kind * 4 + j] = Int32(g.first + fp.cell(j)); ws.value[s * 8 + kind * 4 + j] = fp.weight(j) }
                        for c in 0..<8 {
                            var acc: Float = 0
                            for j in 0..<4 { acc += fp.weight(j) * ls.value[(g.first + fp.cell(j)) * 8 + c] }
                            row[kind * 8 + c] = acc * ss.value[gi * 8 + c] + os.value[gi * 8 + c]
                        }
                    }
                    NeuralTextureModel.writeEncoding(mip: mip, fx: fx, fy: fy, into: row)
                    (ts.value + s * O).update(from: tex.value + texOffsets.value[mip] + (py * extent + px) * O, count: O)
                }
            }
        } } } } } } } } } }

        // Network forward and backward (half-precision weights in the decoder stage, straight-through).
        let ew0 = frozen ? w0.map { Float(Float16($0)) } : w0, ew1 = frozen ? w1.map { Float(Float16($0)) } : w1
        var z1 = matmul(x, ew0, rows: B, inner: F, columns: H); addRowBias(&z1, b0)
        var a1 = z1; siluInPlace(&a1, rows: B, width: H)
        var y = matmul(a1, ew1, rows: B, inner: H, columns: O); addRowBias(&y, b1)
        var dy = [Float](repeating: 0, count: B * O)
        let invB = 1 / Float(B)
        for i in 0..<B * O { dy[i] = 2 * (y[i] - t[i]) * invB }
        let gw1 = transposedProduct(a1, dy, rows: B, left: H, right: O), gb1 = columnSums(dy, rows: B, columns: O)
        var da = matmul(dy, transpose(ew1, rows: H, columns: O), rows: B, inner: O, columns: H)
        multiplySiluDerivative(&da, z1)
        let gw0 = transposedProduct(x, da, rows: B, left: F, right: H), gb0 = columnSums(da, rows: B, columns: H)

        let t1 = Float(step + 1), corr1 = 1 - pow(Adam.beta1, t1), corr2 = 1 - pow(Adam.beta2, t1)
        let rate = settings.networkRate * cosine
        func update(_ p: inout [Float], _ g: [Float], _ k: Int) {
            var m = adam[k], v = adam[k + 1]
            for i in p.indices { Adam.update(&p[i], g[i], &m[i], &v[i], rate: rate, corr1: corr1, corr2: corr2) }
            adam[k] = m; adam[k + 1] = v
        }
        update(&w0, gw0, 0); update(&b0, gb0, 2); update(&w1, gw1, 4); update(&b1, gb1, 6)
        guard !frozen else { return }

        // Latent gradients: d loss / d unorm = d loss / d latent * scale, spread over the corners (serial, in order).
        let dx = matmul(da, transpose(ew0, rows: F, columns: H), rows: B, inner: H, columns: F)
        let mark = Int32(truncatingIfNeeded: step)
        var touched: [Int] = []
        for s in 0..<B {
            for kind in 0..<2 {
                let gi = Int(sampleMip[s]) * 2 + kind
                for j in 0..<4 {
                    let cell = Int(cornerCell[s * 8 + kind * 4 + j]), w = cornerWeight[s * 8 + kind * 4 + j]
                    if stamp[cell] != mark { stamp[cell] = mark; touched.append(cell) }
                    for c in 0..<8 { latentG[cell * 8 + c] += w * dx[s * F + kind * 8 + c] * scale[gi * 8 + c] }
                }
            }
        }
        let latentRate = settings.latentRate * cosine
        for cell in touched {
            for c in 0..<8 {
                let i = cell * 8 + c
                Adam.update(&latents[i], latentG[i], &latentM[i], &latentV[i], rate: latentRate, corr1: corr1, corr2: corr2)
                latents[i] = min(max(latents[i], 0), 1)
                latentG[i] = 0
            }
        }
    }

    func makeModel() -> BlockLatentModel {
        let F = Self.features
        let layers = [
            NeuralTextureModel.Layer(inputs: F, outputs: hidden, weights: w0.map { Float16($0) }, biases: b0),
            NeuralTextureModel.Layer(inputs: hidden, outputs: outputs, weights: w1.map { Float16($0) }, biases: b1),
        ]
        let scales = (0..<mips.count).map { m in (0..<2).map { k in Array(scale[(m * 2 + k) * 8..<(m * 2 + k) * 8 + 8]) } }
        let offsets = (0..<mips.count).map { m in (0..<2).map { k in Array(offset[(m * 2 + k) * 8..<(m * 2 + k) * 8 + 8]) } }
        return BlockLatentModel(name: source.name, size: size, layout: source.layout, aDivisor: source.aDivisor,
                                bDivisor: source.bDivisor, codec: settings.codec, hiddenWidth: hidden,
                                scales: scales, offsets: offsets, levels: levels, layers: layers, sharesMipPairs: paired)
    }
}
