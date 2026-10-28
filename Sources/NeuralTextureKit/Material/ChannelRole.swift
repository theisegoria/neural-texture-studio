import Foundation

/// The role a texture map plays in a PBR material. The network learns every role's values in the
/// texture's own stored domain (sRGB-encoded colour stays sRGB-encoded, normals are (n + 1) / 2),
/// so a decoded value can replace the texel an engine would have fetched from the source map.
public enum ChannelRole: String, CaseIterable, Codable, Sendable, Identifiable, Comparable {
    case albedo, normal, roughness, ambientOcclusion, height, metallic, emissive, bentNormal, cavity

    public var id: String { rawValue }

    /// Network outputs this role occupies.
    public var components: Int {
        switch self {
        case .albedo, .normal, .emissive, .bentNormal: 3
        case .roughness, .ambientOcclusion, .height, .metallic, .cavity: 1
        }
    }

    /// How decoded values map back to the engine's texture semantics.
    public var encoding: ChannelEncoding {
        switch self {
        case .albedo, .emissive: .sRGB
        case .normal, .bentNormal: .unitVector
        default: .linear
        }
    }

    public var title: String {
        switch self {
        case .albedo: "Albedo"
        case .normal: "Normal"
        case .roughness: "Roughness"
        case .ambientOcclusion: "Ambient Occlusion"
        case .height: "Height"
        case .metallic: "Metallic"
        case .emissive: "Emissive"
        case .bentNormal: "Bent Normal"
        case .cavity: "Cavity"
        }
    }

    public var shortTitle: String {
        switch self {
        case .ambientOcclusion: "AO"
        case .bentNormal: "Bent N"
        default: title
        }
    }

    public var symbol: String {
        switch self {
        case .albedo: "paintpalette"
        case .normal: "arrow.up.forward.circle"
        case .roughness: "circle.dotted"
        case .ambientOcclusion: "circle.lefthalf.filled"
        case .height: "mountain.2"
        case .metallic: "sparkle"
        case .emissive: "lightbulb.max"
        case .bentNormal: "arrow.turn.up.right"
        case .cavity: "circle.bottomrighthalf.pattern.checkered"
        }
    }

    /// Stable numeric code used in the container's channel table.
    public var code: UInt8 { UInt8(ChannelRole.allCases.firstIndex(of: self)!) }
    public init?(code: UInt8) {
        guard Int(code) < ChannelRole.allCases.count else { return nil }
        self = ChannelRole.allCases[Int(code)]
    }

    public static func < (a: ChannelRole, b: ChannelRole) -> Bool { a.code < b.code }

    /// File-name tokens that identify the role, most specific first. Matching is on lower-cased
    /// tokens split at non-alphanumerics, plus camel-case boundaries.
    var nameTokens: [[String]] {
        switch self {
        case .albedo: [["albedo"], ["basecolor"], ["base", "color"], ["base", "colour"], ["diffuse"], ["diff"], ["color"], ["colour"], ["col"], ["alb"], ["bc"]]
        case .normal: [["normal"], ["normalgl"], ["normaldx"], ["nrm"], ["nor"], ["norm"], ["nml"], ["n"]]
        case .roughness: [["roughness"], ["rough"], ["rgh"], ["r"]]
        case .ambientOcclusion: [["ambientocclusion"], ["ambient", "occlusion"], ["occlusion"], ["ao"], ["occ"]]
        case .height: [["height"], ["displacement"], ["displace"], ["disp"], ["bump"], ["depth"], ["h"]]
        case .metallic: [["metallic"], ["metalness"], ["metal"], ["mtl"], ["met"], ["m"]]
        case .emissive: [["emissive"], ["emission"], ["emit"], ["glow"], ["illumination"], ["e"]]
        case .bentNormal: [["bentnormal"], ["bent", "normal"], ["bent"], ["bn"]]
        case .cavity: [["cavity"], ["cav"], ["curvature"]]
        }
    }
}

public enum ChannelEncoding: UInt8, Codable, Sendable {
    /// Stored values are used as they are.
    case linear = 0
    /// Stored values are sRGB-encoded colour; convert to linear after decoding.
    case sRGB = 1
    /// Stored values are (n + 1) / 2 of a unit vector; expand with 2v - 1 and normalize.
    case unitVector = 2
}

/// One input map assigned to a role.
public struct ChannelSource: Codable, Sendable, Hashable, Identifiable {
    public var url: URL
    public var role: ChannelRole?
    /// True when the green channel of a normal map follows the DirectX (-Y) convention; it is flipped
    /// to OpenGL (+Y) on import so every normal the network learns uses one convention.
    public var flipGreen: Bool = false
    public var id: URL { url }

    public init(url: URL, role: ChannelRole?, flipGreen: Bool = false) {
        self.url = url; self.role = role; self.flipGreen = flipGreen
    }
}

public enum ChannelDetection {
    public static let imageExtensions: Set<String> = ["png", "tif", "tiff", "exr", "jpg", "jpeg", "tga", "psd", "heic", "bmp"]

    /// Splits a file name into lower-case tokens at separators and camel-case boundaries.
    static func tokens(of name: String) -> [String] {
        var tokens: [String] = []
        var current = ""
        var previous: Character?
        for ch in name {
            if ch.isLetter || ch.isNumber {
                if let p = previous, p.isLowercase, ch.isUppercase, !current.isEmpty { tokens.append(current); current = "" }
                else if let p = previous, p.isLetter != ch.isLetter, !current.isEmpty { tokens.append(current); current = "" }
                current.append(ch)
            } else if !current.isEmpty { tokens.append(current); current = "" }
            previous = ch
        }
        if !current.isEmpty { tokens.append(current) }
        return tokens.map { $0.lowercased() }
    }

    /// Guesses a file's role from its name. Longer, more specific matches win; single-letter
    /// suffixes (`_n`, `_r`) only count as the last token.
    public static func role(forFileName fileName: String) -> ChannelRole? {
        let base = (fileName as NSString).deletingPathExtension
        let tokens = tokens(of: base)
        guard !tokens.isEmpty else { return nil }
        let joined = tokens.joined()
        var best: (role: ChannelRole, score: Int)?
        for role in ChannelRole.allCases {
            for (rank, pattern) in role.nameTokens.enumerated() {
                let single = pattern.count == 1 ? pattern[0] : nil
                var score = 0
                if let single, single.count <= 2 {
                    if tokens.last == single { score = 10 }
                } else if let single {
                    if tokens.contains(single) { score = 100 + single.count * 4 }
                    else if single.count >= 5, joined.hasSuffix(single) { score = 60 + single.count * 4 }
                } else if contains(tokens, pattern) {
                    score = 100 + pattern.joined().count * 4
                }
                if score > 0 {
                    score -= rank
                    if best == nil || score > best!.score { best = (role, score) }
                }
            }
        }
        return best?.role
    }

    /// DirectX-convention normal maps are usually tagged `dx` or `directx`.
    public static func looksDirectX(_ fileName: String) -> Bool {
        let t = tokens(of: (fileName as NSString).deletingPathExtension)
        return t.contains("dx") || t.contains("directx") || t.contains("normaldx")
    }

    private static func contains(_ tokens: [String], _ pattern: [String]) -> Bool {
        guard tokens.count >= pattern.count else { return false }
        for start in 0...(tokens.count - pattern.count) where Array(tokens[start..<start + pattern.count]) == pattern { return true }
        return false
    }

    /// Lists a folder's images with guessed roles. A role guessed for several files keeps the first
    /// in name order; the rest stay unassigned so the user can choose.
    public static func scan(folder: URL) throws -> [ChannelSource] {
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            .filter { imageExtensions.contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        var taken = Set<ChannelRole>()
        return files.map { url in
            var role = role(forFileName: url.lastPathComponent)
            if let r = role { if taken.contains(r) { role = nil } else { taken.insert(r) } }
            return ChannelSource(url: url, role: role, flipGreen: role == .normal && looksDirectX(url.lastPathComponent))
        }
    }
}
