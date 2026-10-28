import Foundation

/// Where each role lives in the network's output vector.
public struct ChannelLayout: Codable, Sendable, Hashable {
    public struct Entry: Codable, Sendable, Hashable {
        public var role: ChannelRole
        public var firstOutput: Int
        public var components: Int { role.components }
    }
    public private(set) var entries: [Entry]
    public var outputs: Int { entries.last.map { $0.firstOutput + $0.components } ?? 0 }
    public var roles: [ChannelRole] { entries.map(\.role) }

    /// Roles in canonical order, one entry each.
    public init(roles: [ChannelRole]) {
        var next = 0
        entries = Set(roles).sorted().map { role in
            defer { next += role.components }
            return Entry(role: role, firstOutput: next)
        }
    }

    public func entry(for role: ChannelRole) -> Entry? { entries.first { $0.role == role } }
}

/// A square power-of-two material in the network's domain: `texels[(y * size + x) * outputs + o]`.
public struct MaterialTarget: Sendable {
    public var name: String
    public var size: Int
    public var layout: ChannelLayout
    public var texels: [Float]
    public var outputs: Int { layout.outputs }

    public init(name: String, size: Int, layout: ChannelLayout, texels: [Float]) {
        precondition(texels.count == size * size * layout.outputs)
        self.name = name; self.size = size; self.layout = layout; self.texels = texels
    }

    /// Exact 2x2 box reduction (mean values; normals are deliberately not renormalized, so the
    /// coarse mips keep the shortening that encodes normal variance).
    public func downsampled() -> MaterialTarget {
        let n = size / 2, o = outputs
        var out = [Float](repeating: 0, count: n * n * o)
        texels.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for y in 0..<n { for x in 0..<n {
                    let a = (2 * y * size + 2 * x) * o, b = a + o, c = a + size * o, d = c + o
                    for k in 0..<o { dst[(y * n + x) * o + k] = 0.25 * (src[a + k] + src[b + k] + src[c + k] + src[d + k]) }
                } }
            }
        }
        return MaterialTarget(name: name, size: n, layout: layout, texels: out)
    }

    /// Mip 0 and its box chain down to 16 x 16 (the trained levels).
    public func mipChain() -> [MaterialTarget] {
        var chain = [self]
        for _ in 1..<NeuralTextureModel.mipCount(forSize: size) { chain.append(chain.last!.downsampled()) }
        return chain
    }

    /// One role's values as interleaved RGBA for previews (single components are replicated to grey).
    public func rgba(for role: ChannelRole) -> [Float] {
        guard let e = layout.entry(for: role) else { return [] }
        return Self.rgba(from: texels, outputs: outputs, entry: e, count: size * size)
    }

    static func rgba(from values: [Float], outputs: Int, entry e: ChannelLayout.Entry, count: Int) -> [Float] {
        var out = [Float](repeating: 1, count: count * 4)
        for i in 0..<count {
            let base = i * outputs + e.firstOutput
            if e.components == 3 {
                for c in 0..<3 { out[i * 4 + c] = values[base + c] }
            } else {
                let v = values[base]; out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v
            }
        }
        return out
    }
}

public enum MaterialImportError: LocalizedError, Equatable {
    case noChannels, duplicateRole(ChannelRole), tooSmall(Int)
    /// A colour or vector role assigned to a single component of a packed map.
    case vectorComponent(ChannelRole)
    /// A component assigned its own role although the map's whole-map role already reads it.
    case overlappingComponent(String, Int)
    public var errorDescription: String? {
        switch self {
        case .noChannels: "Assign a role to at least one texture."
        case .duplicateRole(let role): "Two textures are assigned to \(role.title)."
        case .tooSmall(let size): "Textures must be at least 16 x 16 (largest is \(size))."
        case .vectorComponent(let role): "\(role.title) needs three components; it cannot come from one channel of a packed map."
        case .overlappingComponent(let file, let c): "\(file) uses its \(ChannelSource.componentNames[c]) channel twice."
        }
    }
}

/// Builds training targets from texture files.
public enum MaterialImporter {
    public static let maximumSize = 8192

    /// The training extent for a set of source extents: the largest power of two that does not
    /// exceed the largest side (so nothing is invented), capped at `maximumSize` or `limit`.
    public static func trainingSize(for extents: [(Int, Int)], limit: Int? = nil) -> Int {
        let largest = extents.map { max($0.0, $0.1) }.max() ?? 0
        var size = 16
        while size * 2 <= largest && size * 2 <= min(maximumSize, limit ?? maximumSize) { size *= 2 }
        return size
    }

    /// Loads, resamples and encodes the assigned maps. Unassigned sources are ignored. Each file is
    /// loaded once; packed components are extracted (and inverted where asked) into scalar maps.
    public static func makeTarget(name: String, sources: [ChannelSource], sizeLimit: Int? = nil) throws -> MaterialTarget {
        let assigned = sources.filter { !$0.claims.isEmpty }
        if let problem = ChannelSource.problem(in: assigned) { throw problem }
        // Extents from the file headers, so only one full-resolution image is resident at a time.
        var extents: [(Int, Int)] = []
        for s in assigned {
            if let e = TextureImage.extent(of: s.url) { extents.append(e) }
            else { let i = try TextureImage.load(s.url); extents.append((i.width, i.height)) }
        }
        let largest = extents.map { max($0.0, $0.1) }.max() ?? 0
        guard largest >= 16 else { throw MaterialImportError.tooSmall(largest) }
        let size = trainingSize(for: extents, limit: sizeLimit)
        var maps: [ChannelRole: TextureImage] = [:]
        var flips: [ChannelRole: Bool] = [:]
        for s in assigned {
            let image = try TextureImage.load(s.url).resampled(to: size)
            if let role = s.role { maps[role] = image; flips[role] = s.flipGreen }
            for (k, c) in (s.components ?? []).enumerated() {
                guard let role = c.role else { continue }
                maps[role] = image.component(k, inverted: c.invert)
            }
        }
        return makeTarget(name: name, size: size, maps: maps, flipGreen: flips)
    }

    /// Encodes already-loaded square maps of extent `size` into the network domain.
    public static func makeTarget(name: String, size: Int, maps: [ChannelRole: TextureImage], flipGreen: [ChannelRole: Bool] = [:]) -> MaterialTarget {
        let layout = ChannelLayout(roles: Array(maps.keys))
        let o = layout.outputs, count = size * size
        var texels = [Float](repeating: 0, count: count * o)
        for e in layout.entries {
            let image = maps[e.role]!
            precondition(image.width == size && image.height == size)
            let flip = flipGreen[e.role] ?? false
            for i in 0..<count {
                let p = i * 4, t = i * o + e.firstOutput
                switch e.role.encoding {
                case .unitVector:
                    var n = SIMD3<Float>(image.rgba[p] * 2 - 1, image.rgba[p + 1] * 2 - 1, image.rgba[p + 2] * 2 - 1)
                    if flip { n.y = -n.y }
                    let len = (n * n).sum().squareRoot()
                    n = len > 1e-6 ? n / len : SIMD3(0, 0, 1)
                    for c in 0..<3 { texels[t + c] = (n[c] + 1) * 0.5 }
                case .sRGB, .linear:
                    if e.components == 3 { for c in 0..<3 { texels[t + c] = image.rgba[p + c] } }
                    else { texels[t] = image.rgba[p] }
                }
            }
        }
        return MaterialTarget(name: name, size: size, layout: layout, texels: texels)
    }
}
