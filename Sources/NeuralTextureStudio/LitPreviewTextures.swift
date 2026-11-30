import AppKit
import CoreGraphics
import Foundation
import Metal
import NeuralTextureKit
import RealityKit

/// Display images for every role the lit preview shades with, built off the main actor.
struct LitImageSet: Sendable {
    var images: [ChannelRole: CGImage] = [:]
    var extent = 0
}

/// Off-main image building for the lit preview: material channels and the synthesized environments.
enum LitTextures {
    /// Roles the preview shades with. Height, bent normal and cavity are not used.
    static let shadedRoles: Set<String> = ["albedo", "normal", "roughness", "metallic", "ambientOcclusion", "emissive", "opacity"]

    /// Images for one mip set. Picks the first mip no larger than `maxExtent` so 4K/8K sets stay light.
    nonisolated static func images(levels: [[Float]], layout: ChannelLayout, size: Int, maxExtent: Int = 2048) -> LitImageSet? {
        guard size > 0, !levels.isEmpty else { return nil }
        var mip = 0
        while (size >> mip) > maxExtent, mip + 1 < levels.count { mip += 1 }
        let extent = size >> mip, texels = extent * extent
        let values = levels[mip]
        guard values.count >= texels * layout.outputs else { return nil }
        var set = LitImageSet(extent: extent)
        for role in layout.roles where shadedRoles.contains(role.rawValue) {
            let rgba = ChannelImages.rgba(values, layout: layout, role: role, texels: texels)
            guard !rgba.isEmpty else { continue }
            // Colour roles keep their sRGB tag; data roles (normals, masks) are tagged linear so nothing converts them.
            let image = role.encoding == .sRGB ? ChannelImages.image(rgba, extent: extent) : linearImage(rgba, extent: extent)
            if let image { set.images[role] = image }
        }
        return set
    }

    /// 8-bit RGB in a linear colour space, for normal and scalar maps.
    nonisolated static func linearImage(_ rgba: [Float], extent: Int) -> CGImage? {
        let pixels = extent * extent
        guard rgba.count == pixels * 4, let space = CGColorSpace(name: CGColorSpace.linearSRGB) else { return nil }
        var bytes = [UInt8](repeating: 255, count: pixels * 4)
        for i in 0..<pixels { for c in 0..<3 {
            bytes[i * 4 + c] = UInt8(clamping: Int((min(max(rgba[i * 4 + c], 0), 1) * 255).rounded()))
        } }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
        return CGImage(width: extent, height: extent, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: extent * 4, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: provider,
                       decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// An HDR equirectangular environment for a lighting preset (linear float RGBA).
    nonisolated static func environmentImage(_ preset: LitLighting, width: Int = 512) -> CGImage? {
        let height = width / 2
        var px = [Float](repeating: 1, count: width * height * 4)
        for y in 0..<height {
            let elevation = (0.5 - (Float(y) + 0.5) / Float(height)) * .pi
            for x in 0..<width {
                let azimuth = ((Float(x) + 0.5) / Float(width) - 0.5) * 2 * .pi
                let d = SIMD3<Float>(cos(elevation) * sin(azimuth), sin(elevation), cos(elevation) * cos(azimuth))
                let c = preset.radiance(d)
                let i = (y * width + x) * 4
                px[i] = c.x; px[i + 1] = c.y; px[i + 2] = c.z
            }
        }
        guard let space = CGColorSpace(name: CGColorSpace.extendedLinearSRGB) else { return nil }
        let data = px.withUnsafeBufferPointer { Data(buffer: $0) }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.floatComponents.rawValue
                                | CGBitmapInfo.byteOrder32Little.rawValue)
        return CGImage(width: width, height: height, bitsPerComponent: 32, bitsPerPixel: 128, bytesPerRow: width * 16, space: space,
                       bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    /// Repeat-wrapped, trilinear, anisotropic sampling (the plane tiles its UVs).
    @MainActor static let sampler: MaterialParameters.Texture.Sampler = {
        let d = MTLSamplerDescriptor()
        d.sAddressMode = .repeat; d.tAddressMode = .repeat
        d.minFilter = .linear; d.magFilter = .linear; d.mipFilter = .linear
        d.maxAnisotropy = 8
        return MaterialParameters.Texture.Sampler(d)
    }()

    /// A physically based material from one image set (texture upload runs on RealityKit's async path).
    @MainActor static func material(from set: LitImageSet) async throws -> PhysicallyBasedMaterial {
        func texture(_ name: String, _ semantic: TextureResource.Semantic) async throws -> PhysicallyBasedMaterial.Texture? {
            guard let role = ChannelRole(rawValue: name), let image = set.images[role] else { return nil }
            let resource = try await TextureResource(image: image, options: .init(semantic: semantic))
            return PhysicallyBasedMaterial.Texture(resource, sampler: sampler)
        }
        var m = PhysicallyBasedMaterial()
        if let t = try await texture("albedo", .color) { m.baseColor = .init(tint: .white, texture: t) }
        else { m.baseColor = .init(tint: NSColor(white: 0.72, alpha: 1)) }
        if let t = try await texture("normal", .normal) { m.normal = .init(texture: t) }
        if let t = try await texture("roughness", .raw) { m.roughness = .init(scale: 1, texture: t) } else { m.roughness = 0.5 }
        if let t = try await texture("metallic", .raw) { m.metallic = .init(scale: 1, texture: t) } else { m.metallic = 0.0 }
        if let t = try await texture("ambientOcclusion", .raw) { m.ambientOcclusion = .init(texture: t) }
        // Texture only: with a white colour multiplier RealityKit lit the whole surface as white emission.
        if let t = try await texture("emissive", .color) { m.emissiveColor = .init(texture: t) }
        // Opacity (an opacity map or a base colour's alpha) is a grey linear image; RealityKit reads its red channel.
        if let t = try await texture("opacity", .raw) { m.blending = .transparent(opacity: .init(scale: 1, texture: t)) }
        return m
    }
}

/// Lighting presets: a key and fill directional light plus a matching procedural IBL.
enum LitLighting: String, CaseIterable, Identifiable, Sendable {
    case studio, sunset, overcast
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var symbol: String {
        switch self {
        case .studio: "lightbulb.2"
        case .sunset: "sun.horizon"
        case .overcast: "cloud"
        }
    }

    /// Direction towards the key light (world space, before the rig's rotation).
    var keyDirection: SIMD3<Float> {
        switch self {
        case .studio: normalize(SIMD3(-0.8, 0.9, 0.9))
        case .sunset: normalize(SIMD3(1.0, 0.18, 0.35))
        case .overcast: normalize(SIMD3(0.2, 1.0, 0.3))
        }
    }
    var fillDirection: SIMD3<Float> {
        switch self {
        case .studio: normalize(SIMD3(1.0, 0.3, 0.6))
        case .sunset: normalize(SIMD3(-0.7, 0.6, 0.4))
        case .overcast: normalize(SIMD3(-0.5, 0.4, 0.8))
        }
    }
    /// Illuminance in lux and linear colour.
    var key: (lux: Float, color: SIMD3<Float>) {
        switch self {
        case .studio: (1600, SIMD3(1.0, 0.97, 0.92))
        case .sunset: (2000, SIMD3(1.0, 0.62, 0.34))
        case .overcast: (500, SIMD3(0.92, 0.95, 1.0))
        }
    }
    var fill: (lux: Float, color: SIMD3<Float>) {
        switch self {
        case .studio: (420, SIMD3(0.85, 0.9, 1.0))
        case .sunset: (270, SIMD3(0.45, 0.55, 0.95))
        case .overcast: (190, SIMD3(0.9, 0.92, 0.95))
        }
    }
    /// IBL exposure (RealityKit's `intensityExponent`, in EV).
    var iblExposure: Float {
        switch self {
        case .studio: -0.5
        case .sunset: -0.6
        case .overcast: 0.0
        }
    }

    /// Linear radiance of the synthesized sky/studio for a unit direction.
    nonisolated func radiance(_ d: SIMD3<Float>) -> SIMD3<Float> {
        let up = d.y
        switch self {
        case .studio:
            // Dark floor, grey cyclorama, two large softboxes and a rim strip.
            var c = up < 0 ? SIMD3<Float>(repeating: 0.05) : mix(SIMD3(repeating: 0.12), SIMD3(repeating: 0.22), t: up)
            c += softbox(d, centre: keyDirection, size: 0.35) * SIMD3(6.0, 5.8, 5.5)
            c += softbox(d, centre: fillDirection, size: 0.45) * SIMD3(1.6, 1.7, 1.9)
            c += softbox(d, centre: normalize(SIMD3(0, 0.5, -1)), size: 0.25) * SIMD3(repeating: 3.0)
            return c
        case .sunset:
            let zenith = SIMD3<Float>(0.08, 0.14, 0.38), horizon = SIMD3<Float>(1.4, 0.62, 0.3), ground = SIMD3<Float>(0.09, 0.06, 0.05)
            var c = up >= 0 ? mix(horizon, zenith, t: pow(up, 0.45)) : mix(horizon * 0.25, ground, t: min(-up * 4, 1))
            let sun = max(dot(d, keyDirection), 0)
            c += SIMD3(60, 30, 12) * pow(sun, 900) + SIMD3(1.2, 0.5, 0.2) * pow(sun, 12)
            return c
        case .overcast:
            let sky = mix(SIMD3<Float>(0.9, 0.92, 0.95), SIMD3<Float>(1.3, 1.32, 1.35), t: max(up, 0))
            return up >= 0 ? sky : mix(SIMD3(0.35, 0.34, 0.32), SIMD3(0.18, 0.17, 0.16), t: min(-up * 3, 1))
        }
    }

    private nonisolated func softbox(_ d: SIMD3<Float>, centre: SIMD3<Float>, size: Float) -> Float {
        let a = acos(min(max(dot(d, centre), -1), 1))
        return 1 - smoothstep(size * 0.8, size, a)
    }
    private nonisolated func mix(_ a: SIMD3<Float>, _ b: SIMD3<Float>, t: Float) -> SIMD3<Float> { a + (b - a) * min(max(t, 0), 1) }
    private nonisolated func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
        let t = min(max((x - e0) / (e1 - e0), 0), 1)
        return t * t * (3 - 2 * t)
    }
}
