import Foundation

/// A procedural, tileable "worn painted metal panels" material with all nine roles, generated
/// deterministically so tests, the CLI and the app share one known sample.
public enum DemoMaterial {
    public static let name = "Worn Panels"

    public static func maps(size: Int = 512, seed: UInt64 = 7) -> [ChannelRole: TextureImage] {
        let n = size
        let noise = TileableNoise(seed: seed)
        var height = [Float](repeating: 0, count: n * n)
        var chipped = [Float](repeating: 0, count: n * n)
        var grime = [Float](repeating: 0, count: n * n)
        var glow = [Float](repeating: 0, count: n * n)
        let panels = 4
        for y in 0..<n {
            for x in 0..<n {
                let u = Float(x) / Float(n), v = Float(y) / Float(n)
                // Panels with bevelled seams and a rivet in each corner.
                let pu = u * Float(panels), pv = v * Float(panels)
                let fu = pu - pu.rounded(.down), fv = pv - pv.rounded(.down)
                let edge = min(min(fu, 1 - fu), min(fv, 1 - fv))
                let seam = smoothstep(0.0, 0.035, edge)
                var rivet: Float = 0
                for (cx, cy) in [(0.08, 0.08), (0.92, 0.08), (0.08, 0.92), (0.92, 0.92)] as [(Float, Float)] {
                    let d = ((fu - cx) * (fu - cx) + (fv - cy) * (fv - cy)).squareRoot()
                    rivet = max(rivet, 1 - smoothstep(0.018, 0.03, d))
                }
                let grain = noise.fbm(u * 64, v * 64, octaves: 3, period: 64) * 0.04
                let dents = noise.fbm(u * 6, v * 6, octaves: 4, period: 6) * 0.25
                let wear = noise.fbm(u * 10 + 3.1, v * 10 + 1.7, octaves: 5, period: 10)
                let chip = smoothstep(0.62, 0.68, wear + (1 - seam) * 0.35)
                height[y * n + x] = 0.55 + dents + grain + 0.12 * seam - 0.12 + rivet * 0.18 - chip * 0.05
                chipped[y * n + x] = chip
                grime[y * n + x] = noise.fbm(u * 18 + 9.2, v * 18 + 4.4, octaves: 4, period: 18)
                // A thin emissive status strip on one panel in four.
                let panelIndex = Int(pu.rounded(.down)) + Int(pv.rounded(.down)) * panels
                if panelIndex % 4 == 1, fv > 0.46, fv < 0.54, fu > 0.2, fu < 0.8 {
                    glow[y * n + x] = smoothstep(0.46, 0.48, fv) * (1 - smoothstep(0.52, 0.54, fv))
                }
            }
        }
        func at(_ a: [Float], _ x: Int, _ y: Int) -> Float { a[((y + n) % n) * n + (x + n) % n] }
        var albedo = [Float](repeating: 1, count: n * n * 4), normal = albedo, rough = albedo, ao = albedo
        var heightMap = albedo, metal = albedo, emissive = albedo, bent = albedo, cavity = albedo
        let strength = Float(n) / 64
        for y in 0..<n {
            for x in 0..<n {
                let i = y * n + x, p = i * 4
                let dx = (at(height, x + 1, y) - at(height, x - 1, y)) * 0.5 * strength
                let dy = (at(height, x, y + 1) - at(height, x, y - 1)) * 0.5 * strength
                var nv = SIMD3<Float>(-dx, dy, 1)
                nv /= (nv * nv).sum().squareRoot()
                // Cavity and AO from the height's local relief.
                var blur: Float = 0, wide: Float = 0
                for k in -2...2 { blur += at(height, x + k, y) + at(height, x, y + k) }
                for k in stride(from: -8, through: 8, by: 4) { wide += at(height, x + k, y) + at(height, x, y + k) }
                blur /= 10; wide /= 10
                let h = height[i]
                let cav = min(max(0.5 + (h - blur) * 6, 0), 1)
                let occlusion = min(max(1 - max(wide - h, 0) * 5, 0.15), 1)
                let chip = chipped[i], g = grime[i]
                let paint = SIMD3<Float>(0.62, 0.34, 0.12) * (0.85 + 0.3 * g)
                let steel = SIMD3<Float>(0.56, 0.57, 0.58) * (0.9 + 0.2 * g)
                let base = paint * (1 - chip) + steel * chip
                let dirt = (1 - occlusion) * 0.5
                for c in 0..<3 { albedo[p + c] = base[c] * (1 - dirt) }
                for c in 0..<3 { normal[p + c] = (nv[c] + 1) * 0.5 }
                let r = (0.55 + 0.25 * g) * (1 - chip) + (0.28 + 0.15 * g) * chip + dirt * 0.2
                for c in 0..<3 { rough[p + c] = min(r, 1) }
                for c in 0..<3 { ao[p + c] = occlusion }
                for c in 0..<3 { heightMap[p + c] = min(max(h, 0), 1) }
                for c in 0..<3 { metal[p + c] = chip }
                let e = glow[i]
                emissive[p] = 0.1 * e; emissive[p + 1] = 0.85 * e; emissive[p + 2] = 0.95 * e
                // Bent normal: the shading normal leaned toward the open sky where occluded.
                var b = nv + SIMD3<Float>(0, 0, 1) * (1 - occlusion) * 1.5
                b /= (b * b).sum().squareRoot()
                for c in 0..<3 { bent[p + c] = (b[c] + 1) * 0.5 }
                for c in 0..<3 { cavity[p + c] = cav }
            }
        }
        func image(_ a: [Float], depth: Int = 8) -> TextureImage { TextureImage(width: n, height: n, rgba: a, sourceBitDepth: depth) }
        return [.albedo: image(albedo), .normal: image(normal), .roughness: image(rough), .ambientOcclusion: image(ao),
                .height: image(heightMap, depth: 16), .metallic: image(metal), .emissive: image(emissive),
                .bentNormal: image(bent), .cavity: image(cavity)]
    }

    /// The demo encoded exactly as an import of its PNG files would be (8-bit, height 16-bit).
    public static func target(size: Int = 512, seed: UInt64 = 7) -> MaterialTarget {
        let quantized = maps(size: size, seed: seed).mapValues { image in
            let levels: Float = image.sourceBitDepth == 16 ? 65535 : 255
            return TextureImage(width: image.width, height: image.height,
                                rgba: image.rgba.map { ($0 * levels).rounded() / levels }, sourceBitDepth: image.sourceBitDepth)
        }
        return MaterialImporter.makeTarget(name: name, size: size, maps: quantized)
    }

    /// File names the demo is written with (they exercise role detection).
    public static func fileName(for role: ChannelRole) -> String {
        switch role {
        case .albedo: "WornPanels_BaseColor.png"
        case .normal: "WornPanels_Normal.png"
        case .roughness: "WornPanels_Roughness.png"
        case .ambientOcclusion: "WornPanels_AO.png"
        case .height: "WornPanels_Height.png"
        case .metallic: "WornPanels_Metallic.png"
        case .emissive: "WornPanels_Emissive.png"
        case .bentNormal: "WornPanels_BentNormal.png"
        case .cavity: "WornPanels_Cavity.png"
        case .opacity: "WornPanels_Opacity.png"
        }
    }

    /// Writes the demo maps as PNGs (height 16-bit, scalars grey) into `folder`.
    public static func write(to folder: URL, size: Int = 512, seed: UInt64 = 7) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for (role, image) in maps(size: size, seed: seed) {
            try image.writePNG(to: folder.appending(path: fileName(for: role)), bitDepth: role == .height ? 16 : 8,
                               channels: role.components == 1 ? 1 : 3)
        }
    }
}

@inline(__always) func smoothstep(_ a: Float, _ b: Float, _ x: Float) -> Float {
    let t = min(max((x - a) / (b - a), 0), 1)
    return t * t * (3 - 2 * t)
}

/// Periodic value noise (the lattice wraps at `period`), so the demo tiles seamlessly.
struct TileableNoise {
    var table: [Float]
    init(seed: UInt64) {
        var rng = SplitMix64(seed: seed)
        table = (0..<4096).map { _ in rng.uniform() }
    }
    func lattice(_ x: Int, _ y: Int, _ period: Int) -> Float {
        let px = ((x % period) + period) % period, py = ((y % period) + period) % period
        var h = UInt32(truncatingIfNeeded: px &* 73_856_093) ^ UInt32(truncatingIfNeeded: py &* 19_349_663) ^ UInt32(truncatingIfNeeded: period &* 83_492_791)
        h = (h ^ (h >> 13)) &* 0x5BD1_E995
        return table[Int(h % 4096)]
    }
    func value(_ x: Float, _ y: Float, period: Int) -> Float {
        let x0 = x.rounded(.down), y0 = y.rounded(.down)
        let fx = x - x0, fy = y - y0, ix = Int(x0), iy = Int(y0)
        let sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy)
        let a = lattice(ix, iy, period), b = lattice(ix + 1, iy, period)
        let c = lattice(ix, iy + 1, period), d = lattice(ix + 1, iy + 1, period)
        return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy
    }
    /// Sum of octaves in roughly [0, 1]; each octave doubles the frequency and the period.
    func fbm(_ x: Float, _ y: Float, octaves: Int, period: Int) -> Float {
        var sum: Float = 0, amp: Float = 0.5, total: Float = 0, f: Float = 1, p = period
        for _ in 0..<octaves {
            sum += amp * value(x * f, y * f, period: p)
            total += amp; amp *= 0.5; f *= 2; p *= 2
        }
        return sum / total
    }
}
