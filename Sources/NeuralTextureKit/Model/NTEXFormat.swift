import Foundation

/// The `.ntex` container (version 1.0, or 1.1 when the opacity role is present). Everything is little-endian; see docs/NTEX_FORMAT.md.
///
///     Header, 64 bytes
///       0  char[4]  magic "NTEX"
///       4  u16      major version (1)        6  u16  minor version (0, or 1 with role 9 opacity)
///       8  u32      size (mip 0 extent, square power of two, 16...8192)
///      12  u32      mip count (log2(size) - 3)
///      16  u32      latent channels per grid (8)
///      20  u32      A divisor               24  u32  B divisor
///      28  u32      feature count (25)      32  u32  hidden width
///      36  u32      output count            40  u32  layer count (3)
///      44  u32      channel count           48  u32  name length in bytes (UTF-8)
///      52  u32      flags (0)               56  u64  payload byte count (everything after the header up to the CRC)
///     Channel table: channel count x 4 bytes: u8 role, u8 components, u8 first output, u8 encoding
///     Name: UTF-8 bytes, zero-padded to a multiple of 4
///     Layers: for each layer, f16 weights [inputs][outputs] row-major (padded to 4 bytes), f32 biases [outputs]
///     Grids: for each mip, A then B: u32 cells, f32 scale[8], f32 offset[8], u8 codes[cells * cells * 8] (padded to 4)
///     Trailer: u32 CRC-32 (IEEE) of every preceding byte
public enum NTEXFormat {
    public static let fileExtension = "ntex"
    public static let magic: [UInt8] = Array("NTEX".utf8)
    public static let majorVersion: UInt16 = 1
    /// The newest minor version this code reads and writes.
    public static let currentMinorVersion: UInt16 = 1
    /// Minor version 1 added role code 9 (opacity). Files without it stay 1.0 so older readers load them.
    public static func minorVersion(for layout: ChannelLayout) -> UInt16 {
        layout.roles.contains(.opacity) ? 1 : 0
    }
    /// The minor version stored in an encoded file's header.
    public static func minorVersion(of data: Data) throws -> UInt16 {
        guard data.count >= headerBytes, Array(data.prefix(4)) == magic else { throw ReadError.notNTEX }
        return UInt16(data[data.startIndex + 6]) | UInt16(data[data.startIndex + 7]) << 8
    }
    public static let headerBytes = 64

    public enum ReadError: LocalizedError, Equatable {
        case notNTEX, unsupportedVersion(Int), truncated, corrupt(String), checksum
        public var errorDescription: String? {
            switch self {
            case .notNTEX: "Not a neural texture (.ntex) file."
            case .unsupportedVersion(let v): "Unsupported .ntex major version \(v)."
            case .truncated: "The .ntex file is truncated."
            case .corrupt(let what): "The .ntex file is malformed: \(what)."
            case .checksum: "The .ntex file failed its checksum."
            }
        }
    }

    /// Encodes a model. A model trained with mip-pair sharing is first resampled to one grid pair per
    /// mip (`materializingSharedGrids()`), the only layout `.ntex` 1.x has; `.ntexbc` stores it exactly.
    public static func encode(_ model: NeuralTextureModel) -> Data {
        let model = model.hasPerMipGrids ? model : model.materializingSharedGrids()
        var w = ByteWriter()
        let name = Array(model.name.utf8.prefix(1024))
        w.bytes(magic); w.u16(majorVersion); w.u16(minorVersion(for: model.layout))
        for v in [model.size, model.mips, NeuralTextureModel.latentChannels, model.aDivisor, model.bDivisor,
                  NeuralTextureModel.featureCount, model.hiddenWidth, model.outputs, model.layers.count,
                  model.layout.entries.count, name.count, 0] { w.u32(UInt32(v)) }
        let payloadAt = w.data.count; w.u64(0)
        for e in model.layout.entries {
            w.bytes([e.role.code, UInt8(e.components), UInt8(e.firstOutput), e.role.encoding.rawValue])
        }
        w.bytes(name); w.pad()
        for layer in model.layers {
            for h in layer.weights { w.u16(h.bitPattern) }
            w.pad()
            for b in layer.biases { w.f32(b) }
        }
        for mip in model.grids {
            for g in mip {
                w.u32(UInt32(g.cells))
                for s in g.scale { w.f32(s) }
                for o in g.offset { w.f32(o) }
                w.bytes(g.codes); w.pad()
            }
        }
        let payload = UInt64(w.data.count - headerBytes)
        withUnsafeBytes(of: payload.littleEndian) { w.data.replaceSubrange(payloadAt..<payloadAt + 8, with: $0) }
        w.u32(CRC32.checksum(w.data))
        return w.data
    }

    public static func decode(_ data: Data) throws -> NeuralTextureModel {
        var r = ByteReader(data: data)
        guard data.count >= headerBytes + 4, try r.bytes(4) == magic else { throw ReadError.notNTEX }
        // Any minor is accepted (minors only add role codes or flag meanings); unknown role codes are
        // rejected below as a malformed channel table.
        let major = try r.u16(); _ = try r.u16()
        guard major == majorVersion else { throw ReadError.unsupportedVersion(Int(major)) }
        guard CRC32.checksum(data.prefix(data.count - 4)) == data.suffix(4).withUnsafeBytes({ UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
        else { throw ReadError.checksum }
        let h = try (0..<12).map { _ in Int(try r.u32()) }
        let (size, mips, latents, aDiv, bDiv, features, hidden, outputs, layerCount, channelCount, nameLength) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9], h[10])
        _ = try r.u64()
        guard size >= NeuralTextureModel.minimumSize, size <= MaterialImporter.maximumSize, size.nonzeroBitCount == 1 else { throw ReadError.corrupt("size \(size)") }
        guard mips == NeuralTextureModel.mipCount(forSize: size) else { throw ReadError.corrupt("mip count \(mips)") }
        guard latents == NeuralTextureModel.latentChannels, features == NeuralTextureModel.featureCount else { throw ReadError.corrupt("feature layout") }
        guard layerCount == 3, (1...256).contains(hidden), (1...64).contains(outputs) else { throw ReadError.corrupt("network shape") }
        guard aDiv >= 1, bDiv >= 1, aDiv <= 64, bDiv <= 64 else { throw ReadError.corrupt("divisors") }
        var roles: [ChannelRole] = []
        var expected: [(Int, Int)] = []
        for _ in 0..<channelCount {
            let entry = try r.bytes(4)
            guard let role = ChannelRole(code: entry[0]), Int(entry[1]) == role.components,
                  entry[3] == role.encoding.rawValue else { throw ReadError.corrupt("channel table") }
            roles.append(role); expected.append((Int(entry[2]), role.components))
        }
        let layout = ChannelLayout(roles: roles)
        guard layout.entries.count == channelCount, layout.outputs == outputs,
              zip(layout.entries, expected).allSatisfy({ $0.firstOutput == $1.0 }) else { throw ReadError.corrupt("channel layout") }
        let name = String(decoding: try r.bytes(nameLength), as: UTF8.self); try r.pad()
        var layers: [NeuralTextureModel.Layer] = []
        for (inputs, outs) in [(features, hidden), (hidden, hidden), (hidden, outputs)] {
            let weights = try (0..<inputs * outs).map { _ in Float16(bitPattern: try r.u16()) }
            try r.pad()
            let biases = try (0..<outs).map { _ in try r.f32() }
            layers.append(.init(inputs: inputs, outputs: outs, weights: weights, biases: biases))
        }
        var grids: [[NeuralTextureModel.LatentGrid]] = []
        for m in 0..<mips {
            var pair: [NeuralTextureModel.LatentGrid] = []
            for divisor in [aDiv, bDiv] {
                let cells = Int(try r.u32())
                guard cells == NeuralTextureModel.cells(size: size, mip: m, divisor: divisor) else { throw ReadError.corrupt("grid extent") }
                let scale = try (0..<latents).map { _ in try r.f32() }
                let offset = try (0..<latents).map { _ in try r.f32() }
                let codes = try r.bytes(cells * cells * latents); try r.pad()
                pair.append(.init(cells: cells, scale: scale, offset: offset, codes: codes))
            }
            grids.append(pair)
        }
        guard r.offset == data.count - 4 else { throw ReadError.corrupt("trailing bytes") }
        return NeuralTextureModel(name: name, size: size, layout: layout, aDivisor: aDiv, bDivisor: bDiv,
                                  hiddenWidth: hidden, grids: grids, layers: layers)
    }

    public static func write(_ model: NeuralTextureModel, to url: URL) throws {
        try encode(model).write(to: url, options: .atomic)
    }

    public static func read(_ url: URL) throws -> NeuralTextureModel {
        try decode(Data(contentsOf: url))
    }
}

struct ByteWriter {
    var data = Data()
    mutating func bytes(_ b: [UInt8]) { data.append(contentsOf: b) }
    mutating func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    mutating func f32(_ v: Float) { u32(v.bitPattern) }
    mutating func pad() { while data.count % 4 != 0 { data.append(0) } }
}

struct ByteReader {
    let data: Data
    var offset = 0
    mutating func bytes(_ n: Int) throws -> [UInt8] {
        guard n >= 0, offset + n <= data.count else { throw NTEXFormat.ReadError.truncated }
        defer { offset += n }
        let start = data.startIndex + offset
        return [UInt8](data[start..<start + n])
    }
    private mutating func scalar<T: FixedWidthInteger>(_: T.Type) throws -> T {
        guard offset + MemoryLayout<T>.size <= data.count else { throw NTEXFormat.ReadError.truncated }
        defer { offset += MemoryLayout<T>.size }
        return data.withUnsafeBytes { T(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: T.self)) }
    }
    mutating func u16() throws -> UInt16 { try scalar(UInt16.self) }
    mutating func u32() throws -> UInt32 { try scalar(UInt32.self) }
    mutating func u64() throws -> UInt64 { try scalar(UInt64.self) }
    mutating func f32() throws -> Float { Float(bitPattern: try u32()) }
    mutating func pad() throws { while offset % 4 != 0 { _ = try bytes(1) } }
}

enum CRC32 {
    static let table: [UInt32] = (0..<256).map { i in
        var c = UInt32(i)
        for _ in 0..<8 { c = c & 1 != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
        return c
    }
    static func checksum<D: DataProtocol>(_ data: D) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for region in data.regions {
            region.withUnsafeBytes { raw in
                for b in raw { crc = table[Int((crc ^ UInt32(b)) & 0xFF)] ^ (crc >> 8) }
            }
        }
        return crc ^ 0xFFFF_FFFF
    }
}
