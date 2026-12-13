import Foundation

/// How the latent textures of a block-latent model are stored.
public enum LatentCodec: UInt32, CaseIterable, Codable, Sendable, Identifiable {
    /// Uncompressed RGBA8, four latent channels per texture: for engines that run their own BC7 or
    /// ASTC encoder (the decoder was then fitted to 8-bit latents, not to that encoder's output).
    case rgba8 = 0
    /// BC5 (RGTC2, `bc5_rgUnorm` in Metal), two latent channels per texture, 8 bits per texel. The
    /// decoder is fitted to the BC5-decoded latents, so block compression costs little quality.
    case bc5 = 1

    public var id: UInt32 { rawValue }
    public var title: String { self == .rgba8 ? "RGBA8 (uncompressed)" : "BC5" }
    public var name: String { self == .rgba8 ? "rgba8" : "bc5" }
    public init?(name: String) {
        guard let match = Self.allCases.first(where: { $0.name == name.lowercased() }) else { return nil }
        self = match
    }
    public var channelsPerTexture: Int { self == .rgba8 ? 4 : 2 }
    /// Textures per latent grid (8 channels).
    public var texturesPerGrid: Int { NeuralTextureModel.latentChannels / channelsPerTexture }
    public func levelBytes(extent: Int) -> Int { self == .rgba8 ? extent * extent * 4 : BC5Codec.levelBytes(extent: extent) }
}

/// A neural texture whose latents live in ordinary (optionally block-compressed) mipmapped textures
/// and whose decoder has one hidden layer, so a material shader can sample the latents with the texture
/// unit and decode inline (in the spirit of Weinreich et al., "Real-Time Neural Materials using
/// Block-Compressed Features", Eurographics 2024). Stored as `.ntexbc` (see NTEXBC_FORMAT.md); the
/// `.ntex` format is unchanged.
///
/// Grid A of every mip forms one mip chain and grid B another, each split into `codec.texturesPerGrid`
/// textures of `channelsPerTexture` channels. A mip-paired model (trained with
/// `TrainingSettings.mipPairSharing`) stores only the even mips' levels: odd mip 2k + 1 samples level 2k. Decoding texel (x, y) of mip m: the same wrap-bilinear
/// footprint and features as `.ntex`, except the latent is `(Σ wⱼ tⱼ) · scale + offset`, with tⱼ the
/// decoded unorm texel value (so hardware bilinear sampling computes the sum), then
/// `h = silu(features · W0 + b0)`, `out = h · W1 + b1`.
public struct BlockLatentModel: Sendable {
    public static let layerCount = 2

    public struct Grid: Sendable, Hashable {
        public var cells: Int
        public var scale: [Float]
        public var offset: [Float]
        /// Decoded unorm values, `cells² × 8`, cell-major, channel-minor.
        public var unorm: [Float]
    }

    public var name: String
    public var size: Int
    public var layout: ChannelLayout
    public var aDivisor: Int
    public var bDivisor: Int
    public var codec: LatentCodec
    public var hiddenWidth: Int
    /// `[mip][0 = A, 1 = B]`.
    public private(set) var grids: [[Grid]]
    /// Encoded texture levels `[texture][stored level]`, textures ordered grid A's then grid B's, each
    /// holding latent channels `t · channelsPerTexture ..< (t + 1) · channelsPerTexture`. Stored level j
    /// is mip j, or mip 2j when the model is mip-paired.
    public private(set) var levels: [[[UInt8]]]
    /// True when odd mips share the even mip's latent levels (`.ntexbc` minor 1, mip-paired codec code).
    public private(set) var sharesMipPairs: Bool
    /// 25 -> hidden, hidden -> outputs.
    public var layers: [NeuralTextureModel.Layer]

    public var mips: Int { grids.count }
    public var outputs: Int { layout.outputs }
    /// The mip whose latent level mip `mip` samples (itself, or the even mip below when paired).
    public func latentMip(_ mip: Int) -> Int { sharesMipPairs ? mip & ~1 : mip }
    /// Mips that have stored levels.
    public static func storedMips(mips: Int, paired: Bool) -> [Int] { paired ? Array(stride(from: 0, to: mips, by: 2)) : Array(0..<mips) }

    /// Builds a model from encoded levels and decodes them for the CPU reference path.
    public init(name: String, size: Int, layout: ChannelLayout, aDivisor: Int, bDivisor: Int, codec: LatentCodec,
                hiddenWidth: Int, scales: [[[Float]]], offsets: [[[Float]]], levels: [[[UInt8]]], layers: [NeuralTextureModel.Layer],
                sharesMipPairs: Bool = false) {
        self.name = name; self.size = size; self.layout = layout; self.aDivisor = aDivisor; self.bDivisor = bDivisor
        self.codec = codec; self.hiddenWidth = hiddenWidth; self.levels = levels; self.layers = layers
        self.sharesMipPairs = sharesMipPairs
        let mips = NeuralTextureModel.mipCount(forSize: size), perGrid = codec.texturesPerGrid, cpt = codec.channelsPerTexture
        var grids: [[Grid]] = []
        for m in 0..<mips {
            if sharesMipPairs && m % 2 == 1 { grids.append(grids[m - 1]); continue }
            let stored = sharesMipPairs ? m / 2 : m
            var pair: [Grid] = []
            for (kind, divisor) in [aDivisor, bDivisor].enumerated() {
                let cells = NeuralTextureModel.cells(size: size, mip: m, divisor: divisor)
                var unorm = [Float](repeating: 0, count: cells * cells * 8)
                for t in 0..<perGrid {
                    let values = Self.decodeLevel(levels[kind * perGrid + t][stored], codec: codec, extent: cells)
                    for i in 0..<cells * cells { for c in 0..<cpt { unorm[i * 8 + t * cpt + c] = values[i * cpt + c] } }
                }
                pair.append(Grid(cells: cells, scale: scales[m][kind], offset: offsets[m][kind], unorm: unorm))
            }
            grids.append(pair)
        }
        self.grids = grids
    }

    /// Decodes one stored level to `extent² × channelsPerTexture` unorm floats, texel-major.
    public static func decodeLevel(_ bytes: [UInt8], codec: LatentCodec, extent: Int,
                                   interpolation: BC5Codec.Interpolation = .exact) -> [Float] {
        switch codec {
        case .rgba8: bytes.map { Float($0) / 255 }
        case .bc5: BC5Codec.decode(bytes, extent: extent, interpolation: interpolation)
        }
    }

    /// The same model with its BC5 latents decoded by `interpolation`: what a texture unit that follows
    /// that rule feeds the decoder. The stored bytes are unchanged; an RGBA8 model is returned as it is.
    public func decodingBC5(with interpolation: BC5Codec.Interpolation) -> BlockLatentModel {
        guard codec == .bc5 else { return self }
        var copy = self
        let perGrid = codec.texturesPerGrid, cpt = codec.channelsPerTexture
        for m in 0..<mips {
            if sharesMipPairs && m % 2 == 1 { copy.grids[m] = copy.grids[m - 1]; continue }
            let stored = sharesMipPairs ? m / 2 : m
            for kind in 0..<2 {
                let cells = grids[m][kind].cells
                for t in 0..<perGrid {
                    let values = Self.decodeLevel(levels[kind * perGrid + t][stored], codec: codec, extent: cells, interpolation: interpolation)
                    for i in 0..<cells * cells { for c in 0..<cpt { copy.grids[m][kind].unorm[i * 8 + t * cpt + c] = values[i * cpt + c] } }
                }
            }
        }
        return copy
    }

    /// Encodes one grid level (`cells² × 8` unorm bytes) into the codec's textures for that level.
    public static func encodeGrid(_ bytes: [UInt8], cells: Int, codec: LatentCodec) -> [[UInt8]] {
        let cpt = codec.channelsPerTexture
        return (0..<codec.texturesPerGrid).map { t in
            var slice = [UInt8](repeating: 0, count: cells * cells * cpt)
            for i in 0..<cells * cells { for c in 0..<cpt { slice[i * cpt + c] = bytes[i * 8 + t * cpt + c] } }
            return codec == .bc5 ? BC5Codec.encode(rg: slice, extent: cells) : slice
        }
    }

    /// Bytes an engine keeps resident: latent textures, the dequantisation table and the network.
    public var payloadBytes: Int {
        var n = layers.reduce(0) { $0 + $1.weights.count * 2 + $1.biases.count * 4 }
        n += mips * 2 * 64
        for texture in levels { for level in texture { n += level.count } }
        return n
    }
    public var bitsPerTexel: Double { Double(payloadBytes * 8) / Double(size * size) }

    // MARK: Decoding

    /// Fills `out[0..<25]` for one texel (the reference arithmetic; see the type's documentation).
    @inline(__always)
    public func features(mip: Int, x: Int, y: Int, into out: UnsafeMutablePointer<Float>) {
        let extent = Float(size >> mip)
        let u = (Float(x) + 0.5) / extent, v = (Float(y) + 0.5) / extent
        var fx: Float = 0, fy: Float = 0
        for kind in 0..<2 {
            let g = grids[mip][kind]
            let fp = Footprint(cells: g.cells, gx: u * Float(g.cells) - 0.5, gy: v * Float(g.cells) - 0.5)
            if kind == 0 { fx = fp.fx; fy = fp.fy }
            for c in 0..<NeuralTextureModel.latentChannels {
                var s: Float = 0
                for j in 0..<4 { s += fp.weight(j) * g.unorm[fp.cell(j) * 8 + c] }
                out[kind * 8 + c] = s * g.scale[c] + g.offset[c]
            }
        }
        NeuralTextureModel.writeEncoding(mip: mip, fx: fx, fy: fy, into: out)
    }

    /// Decodes one texel (scalar reference path, the same arithmetic as the C decoder).
    public func decodeTexel(mip: Int, x: Int, y: Int) -> [Float] {
        var input = [Float](repeating: 0, count: NeuralTextureModel.featureCount)
        input.withUnsafeMutableBufferPointer { features(mip: mip, x: x, y: y, into: $0.baseAddress!) }
        var current = input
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

    /// Decodes a whole mip, `[(y * extent + x) * outputs + o]`, batched through BLAS and spread over cores.
    public func decodeMip(_ mip: Int) -> [Float] {
        let extent = size >> mip, count = extent * extent, o = outputs, F = NeuralTextureModel.featureCount
        var result = [Float](repeating: 0, count: count * o)
        let weights = layers.map { $0.weights.map(Float.init) }
        let rowsPerChunk = 4096, chunks = (count + rowsPerChunk - 1) / rowsPerChunk
        result.withUnsafeMutableBufferPointer { dst in
            let base = UncheckedSendable(dst.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                let begin = chunk * rowsPerChunk, rows = min(rowsPerChunk, count - begin)
                var input = [Float](repeating: 0, count: rows * F)
                input.withUnsafeMutableBufferPointer { p in
                    for r in 0..<rows { let i = begin + r; features(mip: mip, x: i % extent, y: i / extent, into: p.baseAddress! + r * F) }
                }
                var width = F
                for (l, layer) in layers.enumerated() {
                    var out = matmul(input, weights[l], rows: rows, inner: width, columns: layer.outputs)
                    addRowBias(&out, layer.biases)
                    if l < layers.count - 1 { siluInPlace(&out) }
                    input = out; width = layer.outputs
                }
                for k in 0..<rows * o { base.value[begin * o + k] = input[k] }
            }
        }
        return result
    }

    /// Every trained mip, decoded.
    public func decodeChain() -> [[Float]] { (0..<mips).map(decodeMip) }
}
