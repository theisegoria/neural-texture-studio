import CoreGraphics
import Foundation
@testable import NeuralTextureKit
@testable import NeuralTextureStudio
import Testing

/// The lit preview's image set, in particular the opacity path (an opacity map or a base colour's alpha).
@Suite struct LitPreviewTests {
    /// 8 x 8 texels: albedo (3), roughness (1) and opacity (1), with opacity a horizontal ramp.
    private func values(extent: Int, layout: ChannelLayout) -> [Float] {
        var v = [Float](repeating: 0, count: extent * extent * layout.outputs)
        let albedo = layout.entry(for: .albedo)!, opacity = layout.entry(for: .opacity)!, rough = layout.entry(for: .roughness)!
        for y in 0..<extent { for x in 0..<extent {
            let i = (y * extent + x) * layout.outputs
            for c in 0..<3 { v[i + albedo.firstOutput + c] = 0.25 * Float(c + 1) }
            v[i + rough.firstOutput] = 0.5
            v[i + opacity.firstOutput] = Float(x) / Float(extent - 1)
        } }
        return v
    }

    private func bytes(_ image: CGImage) -> [UInt8] {
        let w = image.width, h = image.height
        var out = [UInt8](repeating: 0, count: w * h * 4)
        let space = image.colorSpace ?? CGColorSpaceCreateDeviceRGB()
        out.withUnsafeMutableBytes { p in
            let ctx = CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: space,
                                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return out
    }

    @Test func opacityBecomesALinearGreyImage() throws {
        let layout = ChannelLayout(roles: [.albedo, .roughness, .opacity])
        let extent = 8
        let set = try #require(LitTextures.images(levels: [values(extent: extent, layout: layout)], layout: layout, size: extent))
        let opacity = try #require(set.images[.opacity], "the opacity role reaches the lit preview")
        // Data roles must not be colour-converted: the image is tagged linear.
        #expect(opacity.colorSpace?.name == CGColorSpace.linearSRGB)
        let px = bytes(opacity)
        for x in 0..<extent {
            let expected = UInt8((Float(x) / Float(extent - 1) * 255).rounded())
            let i = x * 4
            // RealityKit reads the red channel of an opacity texture; grey keeps every channel equal.
            #expect(px[i] == expected && px[i + 1] == expected && px[i + 2] == expected, "x = \(x)")
        }
        // Colour keeps its sRGB tag; roughness is linear.
        #expect(set.images[.albedo]?.colorSpace?.name != CGColorSpace.linearSRGB)
        #expect(set.images[.roughness]?.colorSpace?.name == CGColorSpace.linearSRGB)
    }

    @Test func withoutOpacityThereIsNoOpacityImage() throws {
        let layout = ChannelLayout(roles: [.albedo, .roughness])
        let extent = 8
        var v = [Float](repeating: 0.5, count: extent * extent * layout.outputs)
        v[0] = 0
        let set = try #require(LitTextures.images(levels: [v], layout: layout, size: extent))
        #expect(set.images[.opacity] == nil)
        #expect(set.images.count == 2)
    }
}
