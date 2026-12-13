import Foundation

/// The role a texture map plays in a PBR material. The network learns every role's values in the
/// texture's own stored domain (sRGB-encoded colour stays sRGB-encoded, normals are (n + 1) / 2),
/// so a decoded value can replace the texel an engine would have fetched from the source map.
public enum ChannelRole: String, CaseIterable, Codable, Sendable, Identifiable, Comparable {
    case albedo, normal, roughness, ambientOcclusion, height, metallic, emissive, bentNormal, cavity
    /// Coverage / alpha (code 9, container minor version 1). New roles are appended so codes stay stable.
    case opacity

    public var id: String { rawValue }

    /// Network outputs this role occupies.
    public var components: Int {
        switch self {
        case .albedo, .normal, .emissive, .bentNormal: 3
        case .roughness, .ambientOcclusion, .height, .metallic, .cavity, .opacity: 1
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
        case .opacity: "Opacity"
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
        case .opacity: "circle.dashed"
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
        case .opacity: [["opacity"], ["transparency"], ["alpha"], ["mask"]]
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

/// A scalar role taken from one component (R, G, B or A) of a packed map.
public struct ComponentAssignment: Codable, Sendable, Hashable {
    public var role: ChannelRole?
    /// Stores 1 - v (smoothness / glossiness packed as roughness).
    public var invert: Bool

    public init(_ role: ChannelRole?, invert: Bool = false) { self.role = role; self.invert = invert }
    public static let unused = ComponentAssignment(nil)
}

/// One input map. `role` takes the map as a whole (RGB for colour and vectors, R for scalars);
/// `components` additionally (or instead) assigns scalar roles to individual components, as for
/// packed ORM / MaskMap textures or a base colour whose alpha is opacity.
public struct ChannelSource: Codable, Sendable, Hashable, Identifiable {
    public static let componentNames = ["R", "G", "B", "A"]

    public var url: URL
    public var role: ChannelRole?
    /// True when the green channel of a normal map follows the DirectX (-Y) convention; it is flipped
    /// to OpenGL (+Y) on import so every normal the network learns uses one convention.
    public var flipGreen: Bool = false
    /// Per-component (R, G, B, A) assignments, or nil for an ordinary single-role map. Components the
    /// whole-map `role` reads (the first `role.components` from R) must stay unassigned.
    public var components: [ComponentAssignment]?
    /// The file has an alpha channel (so A can be assigned).
    public var hasAlpha: Bool = false
    /// The packed layout the file name matched, for display ("ORM", "Mask Map", ...).
    public var packedLayoutName: String?
    /// Whether R, G and B differ (checked at scan time for maps given a scalar role); nil when unknown.
    /// A scalar map with distinct channels may be a packed map that name detection missed.
    public var hasDistinctChannels: Bool?
    public var id: URL { url }

    public init(url: URL, role: ChannelRole?, flipGreen: Bool = false, components: [ComponentAssignment]? = nil,
                hasAlpha: Bool = false, packedLayoutName: String? = nil) {
        self.url = url; self.role = role; self.flipGreen = flipGreen
        self.components = components.map { Self.padded($0) }
        self.hasAlpha = hasAlpha; self.packedLayoutName = packedLayoutName
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        url = try c.decode(URL.self, forKey: .url)
        role = try c.decodeIfPresent(ChannelRole.self, forKey: .role)
        flipGreen = try c.decodeIfPresent(Bool.self, forKey: .flipGreen) ?? false
        components = try c.decodeIfPresent([ComponentAssignment].self, forKey: .components).map { Self.padded($0) }
        hasAlpha = try c.decodeIfPresent(Bool.self, forKey: .hasAlpha) ?? false
        packedLayoutName = try c.decodeIfPresent(String.self, forKey: .packedLayoutName)
        hasDistinctChannels = try c.decodeIfPresent(Bool.self, forKey: .hasDistinctChannels)
    }

    static func padded(_ c: [ComponentAssignment]) -> [ComponentAssignment] {
        Array((c + Array(repeating: .unused, count: 4)).prefix(4))
    }

    /// Every role this source supplies: the whole-map role first, then component roles in R...A order.
    public var roles: [ChannelRole] { claims.map(\.role) }
    /// True when any component carries its own role.
    public var isPacked: Bool { components?.contains { $0.role != nil } ?? false }

    /// (role, component index or nil for the whole map) for every assigned role.
    public var claims: [(role: ChannelRole, component: Int?)] {
        var out: [(ChannelRole, Int?)] = []
        if let role { out.append((role, nil)) }
        for (i, c) in (components ?? []).enumerated() { if let r = c.role { out.append((r, i)) } }
        return out
    }

    /// The components the whole-map role reads (none without a role).
    public var wholeRoleComponents: Range<Int> { 0..<(role?.components ?? 0) }

    /// Assigns `role` to `source` (as a whole when `component` is nil, else to that component) and
    /// clears it everywhere else, so no role is claimed twice. A whole-map role clears the
    /// components it now reads; vector roles cannot go to a single component and are ignored there.
    public static func assign(_ role: ChannelRole?, to source: URL, component: Int? = nil, invert: Bool? = nil,
                              in sources: inout [ChannelSource]) {
        guard let i = sources.firstIndex(where: { $0.url == source }) else { return }
        if let component {
            guard (0..<4).contains(component), role.map({ $0.components == 1 }) ?? true else { return }
            if let role { clear(role, in: &sources) }
            var comps = sources[i].components ?? Array(repeating: .unused, count: 4)
            comps[component].role = role
            if let invert { comps[component].invert = invert }
            sources[i].components = comps
            if sources[i].wholeRoleComponents.contains(component) { sources[i].role = nil }
        } else {
            if let role { clear(role, in: &sources) }
            sources[i].role = role
            if var comps = sources[i].components {
                for k in sources[i].wholeRoleComponents { comps[k] = .unused }
                sources[i].components = comps
            }
        }
    }

    /// Turns per-component (packed) editing on or off. Turning it on for a map with a scalar whole-map
    /// role moves that role to R, so a packed map that detection took for a single scalar (an ORM file
    /// guessed as ambient occlusion, say) can be split without first setting it to Unused. Turning it off
    /// drops the component roles, restoring a lone R role as the whole-map role.
    public static func setPerComponent(_ on: Bool, source: URL, in sources: inout [ChannelSource]) {
        guard let i = sources.firstIndex(where: { $0.url == source }) else { return }
        if on {
            var comps = sources[i].components ?? Array(repeating: .unused, count: 4)
            if let role = sources[i].role, role.components == 1 {
                comps[0] = ComponentAssignment(role)
                sources[i].role = nil
            }
            sources[i].components = comps
        } else {
            if let comps = sources[i].components, sources[i].role == nil, let r = comps[0].role, !comps[0].invert,
               comps.dropFirst().allSatisfy({ $0.role == nil }) {
                sources[i].role = r
            }
            sources[i].components = nil
        }
    }

    /// True when the per-component toggle should be offered: while editing is on, for unassigned maps,
    /// maps with a scalar whole-map role whose R, G and B differ (or are not known to match: possibly a
    /// packed map detection missed), and colour maps with alpha. A grey roughness map does not offer it.
    public var canSplitComponents: Bool {
        if components != nil { return true }
        guard let role else { return true }
        return (role.components == 1 && hasDistinctChannels != false) || (hasAlpha && role.components < 4)
    }

    /// Sets the invert flag of one component.
    public static func setInvert(_ invert: Bool, source: URL, component: Int, in sources: inout [ChannelSource]) {
        guard let i = sources.firstIndex(where: { $0.url == source }), (0..<4).contains(component) else { return }
        var comps = sources[i].components ?? Array(repeating: .unused, count: 4)
        comps[component].invert = invert
        sources[i].components = comps
    }

    private static func clear(_ role: ChannelRole, in sources: inout [ChannelSource]) {
        for j in sources.indices {
            if sources[j].role == role { sources[j].role = nil }
            if var comps = sources[j].components {
                for k in comps.indices where comps[k].role == role { comps[k].role = nil }
                sources[j].components = comps
            }
        }
    }

    /// Why a set of sources cannot be imported, or nil.
    public static func problem(in sources: [ChannelSource]) -> MaterialImportError? {
        var seen = Set<ChannelRole>()
        var any = false
        for s in sources {
            for (role, component) in s.claims {
                any = true
                if !seen.insert(role).inserted { return .duplicateRole(role) }
                if let component {
                    if role.components != 1 { return .vectorComponent(role) }
                    if s.wholeRoleComponents.contains(component) { return .overlappingComponent(s.url.lastPathComponent, component) }
                }
            }
        }
        return any ? nil : .noChannels
    }
}

/// A packed-map naming convention: file-name patterns and the role of each component.
public struct PackedLayout: Sendable, Hashable {
    public var name: String
    /// Token sequences (as `ChannelDetection.tokens` produces them). Single tokens of three letters or
    /// fewer only match as the last token.
    public var patterns: [[String]]
    /// R, G, B, A.
    public var components: [ComponentAssignment]

    public init(name: String, patterns: [[String]], components: [ComponentAssignment]) {
        self.name = name; self.patterns = patterns; self.components = ChannelSource.padded(components)
    }

    /// Known conventions, most specific first.
    public static let known: [PackedLayout] = {
        let ao = ComponentAssignment(.ambientOcclusion), r = ComponentAssignment(.roughness), m = ComponentAssignment(.metallic)
        let smooth = ComponentAssignment(.roughness, invert: true), none = ComponentAssignment.unused
        return [
            PackedLayout(name: "Metallic Smoothness", patterns: [["metallicsmoothness"], ["metallic", "smoothness"], ["metal", "smoothness"],
                                                                 ["metallic", "gloss"], ["metallic", "glossiness"]],
                         components: [m, none, none, smooth]),
            PackedLayout(name: "Mask Map", patterns: [["maskmap"], ["mask", "map"]], components: [m, ao, none, smooth]),
            PackedLayout(name: "ORM", patterns: [["occlusion", "roughness", "metallic"], ["occlusion", "roughness", "metalness"],
                                                 ["occlusionroughnessmetallic"], ["orm"]], components: [ao, r, m]),
            PackedLayout(name: "ARM", patterns: [["ao", "roughness", "metallic"], ["ao", "rough", "metal"], ["arm"]], components: [ao, r, m]),
            PackedLayout(name: "RMA", patterns: [["roughness", "metallic", "ao"], ["roughness", "metallic", "occlusion"], ["rma"]], components: [r, m, ao]),
            PackedLayout(name: "MRA", patterns: [["metallic", "roughness", "ao"], ["metallic", "roughness", "occlusion"], ["mra"]], components: [m, r, ao]),
            PackedLayout(name: "Smoothness", patterns: [["smoothness"], ["glossiness"], ["gloss"]], components: [smooth]),
        ]
    }()
}

public enum ChannelDetection {
    public static let imageExtensions: Set<String> = ["png", "tif", "tiff", "exr", "jpg", "jpeg", "tga", "psd", "heic", "bmp"]
    /// Formats whose base-colour alpha is offered as opacity.
    public static let alphaExtensions: Set<String> = ["png", "tif", "tiff", "exr"]
    /// Tokens that only identify a role as the last token, and then only weakly.
    static let lastTokenOnly: Set<String> = ["mask"]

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
                if let single, single.count <= 2 || lastTokenOnly.contains(single) {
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

    /// The packed-map convention a file name follows, if any.
    public static func packedLayout(forFileName fileName: String, layouts: [PackedLayout] = PackedLayout.known) -> PackedLayout? {
        var tokens = tokens(of: (fileName as NSString).deletingPathExtension)
        // Ignore trailing resolution tags ("_4k", "_2048").
        while let last = tokens.last, tokens.count > 1, last.allSatisfy(\.isNumber) || (last == "k" && tokens[tokens.count - 2].allSatisfy(\.isNumber)) {
            tokens.removeLast()
        }
        guard !tokens.isEmpty else { return nil }
        let joined = tokens.joined()
        for layout in layouts {
            for pattern in layout.patterns {
                if pattern.count == 1 {
                    let t = pattern[0]
                    if t.count <= 3 { if tokens.last == t { return layout } }
                    else if tokens.contains(t) || (t.count >= 7 && joined.hasSuffix(t)) { return layout }
                } else if contains(tokens, pattern) { return layout }
            }
        }
        return nil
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

    /// Lists a folder's images with guessed roles. Single maps claim roles first (in name order), then
    /// packed maps' components, then a base colour's varying alpha as opacity when no opacity map
    /// exists. A role is never claimed twice; later claimants stay unassigned for the user to choose.
    public static func scan(folder: URL) throws -> [ChannelSource] {
        if let bundle = try materialBundleSources(folder: folder) { return bundle }
        let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            .filter { imageExtensions.contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        return assignRoles(files: files, hasAlpha: { TextureImage.hasAlphaChannel($0) },
                           varyingAlpha: { TextureImage.hasVaryingAlpha($0) },
                           distinctChannels: { TextureImage.hasDistinctColourChannels($0) })
    }

    /// A `.pbrmaterial` bundle (Material Lab's documented export: `manifest.json` with a `maps` object naming each
    /// map's file) is read by its manifest instead of by file names: each role comes from its map, metalness from the
    /// packed ORM's blue channel (its other channels repeat the AO and roughness maps), and a normal map recorded as
    /// Y-down (`recipe.normal_y_down`) is flipped. Maps Neural Texture Studio has no role for (convexity, edge, slope)
    /// are left out. Returns nil when the folder is not such a bundle, so `scan` falls back to file names.
    public static func materialBundleSources(folder: URL) throws -> [ChannelSource]? {
        let manifestURL = folder.appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let maps = json["maps"] as? [String: Any] else { return nil }
        func file(_ key: String) -> URL? {
            let entry = maps[key]
            let name = (entry as? String) ?? ((entry as? [String: Any])?["file"] as? String) ?? ((entry as? [String: Any])?["filename"] as? String)
            guard let name, !name.contains("/"), !name.hasPrefix(".") else { return nil }
            let url = folder.appendingPathComponent(name)
            return FileManager.default.fileExists(atPath: url.path) ? url : nil
        }
        let recipe = json["recipe"] as? [String: Any]
        let yDown = (recipe?["normal_y_down"] as? Bool) ?? false
        let roles: [(String, ChannelRole)] = [("albedo", .albedo), ("normal", .normal), ("roughness", .roughness), ("ao", .ambientOcclusion),
                                              ("height", .height), ("bent_normal", .bentNormal), ("cavity", .cavity), ("emissive", .emissive)]
        var sources: [ChannelSource] = []
        for (key, role) in roles {
            guard let url = file(key) else { continue }
            // Material Lab writes the bent normal with the same green sign as the standard normal.
            var source = ChannelSource(url: url, role: role, flipGreen: (role == .normal || role == .bentNormal) && yDown,
                                       hasAlpha: role == .albedo && TextureImage.hasAlphaChannel(url))
            if role.components == 1 { source.hasDistinctChannels = TextureImage.hasDistinctColourChannels(url) }
            sources.append(source)
        }
        if let metallicURL = file("metallic") {
            sources.append(ChannelSource(url: metallicURL, role: .metallic))
        } else if let orm = file("orm") {
            var components = Array(repeating: ComponentAssignment.unused, count: 4)
            components[2] = ComponentAssignment(.metallic)
            sources.append(ChannelSource(url: orm, role: nil, components: components, packedLayoutName: "ORM (metalness only)"))
        }
        return sources.isEmpty ? nil : sources
    }

    /// The role assignment behind `scan`, with alpha probes injectable for tests.
    static func assignRoles(files: [URL], hasAlpha: (URL) -> Bool, varyingAlpha: (URL) -> Bool,
                            distinctChannels: (URL) -> Bool? = { _ in nil }) -> [ChannelSource] {
        var taken = Set<ChannelRole>()
        var sources = files.map { url -> ChannelSource in
            let name = url.lastPathComponent
            let alpha = alphaExtensions.contains(url.pathExtension.lowercased()) && hasAlpha(url)
            if let packed = packedLayout(forFileName: name) {
                return ChannelSource(url: url, role: nil, components: packed.components, hasAlpha: alpha, packedLayoutName: packed.name)
            }
            var role = role(forFileName: name)
            if let r = role { if taken.contains(r) { role = nil } else { taken.insert(r) } }
            return ChannelSource(url: url, role: role, flipGreen: role == .normal && looksDirectX(name), hasAlpha: alpha)
        }
        for i in sources.indices where sources[i].role?.components == 1 { sources[i].hasDistinctChannels = distinctChannels(sources[i].url) }
        for i in sources.indices where sources[i].components != nil {
            for k in 0..<4 {
                guard let r = sources[i].components![k].role else { continue }
                if taken.contains(r) { sources[i].components![k].role = nil } else { taken.insert(r) }
            }
        }
        if !taken.contains(.opacity),
           let i = sources.firstIndex(where: { $0.role == .albedo && $0.hasAlpha }), varyingAlpha(sources[i].url) {
            var comps = sources[i].components ?? Array(repeating: .unused, count: 4)
            comps[3] = ComponentAssignment(.opacity)
            sources[i].components = comps
        }
        return sources
    }
}
