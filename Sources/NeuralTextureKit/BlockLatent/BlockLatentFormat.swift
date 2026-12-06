import Foundation

/// The `.ntexbc` container (block-compressed latents, version 1.0, or 1.1 for mip-paired latents),
/// separate from and independent of `.ntex` 1.x. Everything is little-endian; see NTEXBC_FORMAT.md.
///
///     Header, 64 bytes
///       0  char[4]  magic "NTBC"
///       4  u16      major version (1)        6  u16  minor version (0, or 1 when mip-paired)
///       8  u32      size (mip 0 extent)     12  u32  mip count (log2(size) - 3)
///      16  u32      latent codec (0 RGBA8, 1 BC5; 2 and 3 are the same with mip-paired levels, minor 1)
///      20  u32      A divisor               24  u32  B divisor
///      28  u32      feature count (25)      32  u32  hidden width
///      36  u32      output count            40  u32  layer count (2)
///      44  u32      channel count           48  u32  name length in bytes (UTF-8)
///      52  u32      flags (0)               56  u64  payload byte count
///     Channel table: channel count x 4 bytes: u8 role, u8 components, u8 first output, u8 encoding
///     Name: UTF-8 bytes, zero-padded to a multiple of 4
///     Layers: for each layer, f16 weights [inputs][outputs] row-major (padded to 4), f32 biases [outputs]
///     Dequantisation: for each mip, A then B: f32 scale[8], f32 offset[8]
///     Textures: grid A's textures then grid B's; for each texture, for each stored mip (every mip, or
///       the even mips when mip-paired):
///       u32 extent, u32 byte count, level bytes (padded to 4)
///     Trailer: u32 CRC-32 (IEEE) of every preceding byte
public enum BlockLatentFormat {
    public static let fileExtension = "ntexbc"
    public static let magic: [UInt8] = Array("NTBC".utf8)
    public static let majorVersion: UInt16 = 1
    /// The newest minor version this code reads and writes (1 added the mip-paired codec codes 2 and 3).
    public static let currentMinorVersion: UInt16 = 1
    /// The minor version a model is written with: 0 unless it is mip-paired, so 1.0 readers keep
    /// reading every file they can decode.
    public static func minorVersion(for model: BlockLatentModel) -> UInt16 { model.sharesMipPairs ? 1 : 0 }
    /// The minor version of files without mip pairs (kept for source compatibility).
    public static let minorVersion: UInt16 = 0
    /// The codec field: the codec, plus 2 when mip-paired (codes a 1.0 reader rejects before reading on).
    public static func codecCode(for model: BlockLatentModel) -> UInt32 { model.codec.rawValue | (model.sharesMipPairs ? 2 : 0) }
    public static let headerBytes = 64

    public enum ReadError: LocalizedError, Equatable {
        case notNTEXBC, unsupportedVersion(Int), truncated, corrupt(String), checksum, unsupportedCodec(Int)
        public var errorDescription: String? {
            switch self {
            case .notNTEXBC: "Not a block-latent neural texture (.ntexbc) file."
            case .unsupportedVersion(let v): "Unsupported .ntexbc major version \(v)."
            case .truncated: "The .ntexbc file is truncated."
            case .corrupt(let what): "The .ntexbc file is malformed: \(what)."
            case .unsupportedCodec(let code): "The .ntexbc file uses latent codec \(code), which this version does not know (written by a newer version)."
            case .checksum: "The .ntexbc file failed its checksum."
            }
        }
    }

    public static func encode(_ model: BlockLatentModel) -> Data {
        var w = ByteWriter()
        let name = Array(model.name.utf8.prefix(1024))
        w.bytes(magic); w.u16(majorVersion); w.u16(minorVersion(for: model))
        for v in [model.size, model.mips, Int(codecCode(for: model)), model.aDivisor, model.bDivisor,
                  NeuralTextureModel.featureCount, model.hiddenWidth, model.outputs, model.layers.count,
                  model.layout.entries.count, name.count, 0] { w.u32(UInt32(v)) }
        let payloadAt = w.data.count; w.u64(0)
        for e in model.layout.entries { w.bytes([e.role.code, UInt8(e.components), UInt8(e.firstOutput), e.role.encoding.rawValue]) }
        w.bytes(name); w.pad()
        for layer in model.layers {
            for h in layer.weights { w.u16(h.bitPattern) }
            w.pad()
            for b in layer.biases { w.f32(b) }
        }
        for mip in model.grids { for g in mip { for s in g.scale { w.f32(s) }; for o in g.offset { w.f32(o) } } }
        let perGrid = model.codec.texturesPerGrid
        let stored = BlockLatentModel.storedMips(mips: model.mips, paired: model.sharesMipPairs)
        for (t, texture) in model.levels.enumerated() {
            for (j, level) in texture.enumerated() {
                w.u32(UInt32(model.grids[stored[j]][t / perGrid].cells)); w.u32(UInt32(level.count))
                w.bytes(level); w.pad()
            }
        }
        let payload = UInt64(w.data.count - headerBytes)
        withUnsafeBytes(of: payload.littleEndian) { w.data.replaceSubrange(payloadAt..<payloadAt + 8, with: $0) }
        w.u32(CRC32.checksum(w.data))
        return w.data
    }

    public static func decode(_ data: Data) throws -> BlockLatentModel {
        var r = ByteReader(data: data)
        func read<T>(_ body: () throws -> T) throws -> T {
            do { return try body() } catch NTEXFormat.ReadError.truncated { throw ReadError.truncated }
        }
        guard data.count >= headerBytes + 4, try read({ try r.bytes(4) }) == magic else { throw ReadError.notNTEXBC }
        let major = try read { try r.u16() }; _ = try read { try r.u16() }
        guard major == majorVersion else { throw ReadError.unsupportedVersion(Int(major)) }
        guard CRC32.checksum(data.prefix(data.count - 4)) == data.suffix(4).withUnsafeBytes({ UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
        else { throw ReadError.checksum }
        let h = try (0..<12).map { _ in Int(try read { try r.u32() }) }
        let (size, mips, codecCode, aDiv, bDiv, features, hidden, outputs, layerCount, channelCount, nameLength) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9], h[10])
        _ = try read { try r.u64() }
        guard size >= NeuralTextureModel.minimumSize, size <= MaterialImporter.maximumSize, size.nonzeroBitCount == 1 else { throw ReadError.corrupt("size \(size)") }
        guard mips == NeuralTextureModel.mipCount(forSize: size) else { throw ReadError.corrupt("mip count \(mips)") }
        guard (0...3).contains(codecCode), let codec = LatentCodec(rawValue: UInt32(codecCode & 1)) else {
            throw ReadError.unsupportedCodec(codecCode)
        }
        let paired = codecCode & 2 != 0
        guard features == NeuralTextureModel.featureCount, layerCount == BlockLatentModel.layerCount,
              (1...256).contains(hidden), (1...64).contains(outputs) else { throw ReadError.corrupt("network shape") }
        guard aDiv >= 1, bDiv >= 1, aDiv <= 64, bDiv <= 64 else { throw ReadError.corrupt("divisors") }
        var roles: [ChannelRole] = [], firsts: [Int] = []
        for _ in 0..<channelCount {
            let entry = try read { try r.bytes(4) }
            guard let role = ChannelRole(code: entry[0]), Int(entry[1]) == role.components, entry[3] == role.encoding.rawValue
            else { throw ReadError.corrupt("channel table") }
            roles.append(role); firsts.append(Int(entry[2]))
        }
        let layout = ChannelLayout(roles: roles)
        guard layout.entries.count == channelCount, layout.outputs == outputs,
              zip(layout.entries, firsts).allSatisfy({ $0.firstOutput == $1 }) else { throw ReadError.corrupt("channel layout") }
        let name = String(decoding: try read { try r.bytes(nameLength) }, as: UTF8.self); try read { try r.pad() }
        var layers: [NeuralTextureModel.Layer] = []
        for (inputs, outs) in [(features, hidden), (hidden, outputs)] {
            let weights = try (0..<inputs * outs).map { _ in Float16(bitPattern: try read { try r.u16() }) }
            try read { try r.pad() }
            let biases = try (0..<outs).map { _ in try read { try r.f32() } }
            layers.append(.init(inputs: inputs, outputs: outs, weights: weights, biases: biases))
        }
        var scales: [[[Float]]] = [], offsets: [[[Float]]] = []
        for _ in 0..<mips {
            var s: [[Float]] = [], o: [[Float]] = []
            for _ in 0..<2 {
                s.append(try (0..<8).map { _ in try read { try r.f32() } })
                o.append(try (0..<8).map { _ in try read { try r.f32() } })
            }
            scales.append(s); offsets.append(o)
        }
        var levels: [[[UInt8]]] = []
        for t in 0..<2 * codec.texturesPerGrid {
            let divisor = t < codec.texturesPerGrid ? aDiv : bDiv
            var texture: [[UInt8]] = []
            for m in BlockLatentModel.storedMips(mips: mips, paired: paired) {
                let extent = Int(try read { try r.u32() }), count = Int(try read { try r.u32() })
                guard extent == NeuralTextureModel.cells(size: size, mip: m, divisor: divisor),
                      count == codec.levelBytes(extent: extent) else { throw ReadError.corrupt("texture level extent") }
                texture.append(try read { try r.bytes(count) }); try read { try r.pad() }
            }
            levels.append(texture)
        }
        guard r.offset == data.count - 4 else { throw ReadError.corrupt("trailing bytes") }
        return BlockLatentModel(name: name, size: size, layout: layout, aDivisor: aDiv, bDivisor: bDiv, codec: codec,
                                hiddenWidth: hidden, scales: scales, offsets: offsets, levels: levels, layers: layers,
                                sharesMipPairs: paired)
    }

    public static func write(_ model: BlockLatentModel, to url: URL) throws { try encode(model).write(to: url, options: .atomic) }
    public static func read(_ url: URL) throws -> BlockLatentModel { try decode(Data(contentsOf: url)) }
}
