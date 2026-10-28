import CoreGraphics
import Foundation
import ImageIO

/// What the same material costs and looks like as conventional block-compressed textures, encoded
/// and decoded with ImageIO's built-in BC and ASTC encoders (KTX containers), mip by mip over the
/// same chain the neural model covers.
///
/// Packing follows common engine practice:
/// - colour roles (albedo, emissive): BC7, or ASTC 4x4
/// - unit vectors (normal, bent normal): two-channel XY with Z reconstructed, as BC5, or ASTC 4x4
/// - scalars, three per texture (roughness, AO, metallic, then height, cavity): BC7 for three, BC5 for
///   two, BC4 for one; ASTC 4x4 for any count
public struct BlockCompressionBaseline: Sendable {
    public enum Codec: String, CaseIterable, Codable, Sendable, Identifiable {
        case bc, astc4x4
        public var id: String { rawValue }
        public var title: String { self == .bc ? "BC7 / BC5 / BC4" : "ASTC 4x4" }
        public var shortTitle: String { self == .bc ? "BC" : "ASTC 4x4" }
    }

    public struct Texture: Sendable, Hashable {
        public var roles: [ChannelRole]
        public var format: String
        public var bytes: Int
    }

    public var codec: Codec
    public var textures: [Texture]
    public var report: QualityReport
    public var bytes: Int { textures.reduce(0) { $0 + $1.bytes } }

    public enum BaselineError: LocalizedError {
        case encode(String)
        public var errorDescription: String? {
            if case .encode(let f) = self { return "ImageIO could not encode \(f)." }
            return nil
        }
    }

    private enum Format {
        case bc7, bc5, bc4, astc
        var name: String {
            switch self { case .bc7: "BC7"; case .bc5: "BC5"; case .bc4: "BC4"; case .astc: "ASTC 4x4" }
        }
        var bytesPerBlock: Int { self == .bc4 ? 8 : 16 }
        var options: [CFString: Any] {
            switch self {
            case .astc: [kCGImagePropertyEncoder: kCGImagePropertyASTCEncoder, kCGImagePropertyASTCBlockSize: kCGImagePropertyASTCBlockSize4x4]
            case .bc7: [kCGImagePropertyEncoder: kCGImagePropertyBCEncoder, kCGImagePropertyBCFormat: 0x8E8C]
            case .bc5: [kCGImagePropertyEncoder: kCGImagePropertyBCEncoder, kCGImagePropertyBCFormat: 0x8DBD]
            case .bc4: [kCGImagePropertyEncoder: kCGImagePropertyBCEncoder, kCGImagePropertyBCFormat: 0x8DBB]
            }
        }
    }

    /// One texture's slots: which output index feeds R, G, B.
    private struct Plan { var roles: [ChannelRole]; var sources: [Int]; var format: Format; var unitVector: Bool }

    public static func measure(_ target: MaterialTarget, codec: Codec) throws -> BlockCompressionBaseline {
        let chain = target.mipChain()
        let layout = target.layout, o = layout.outputs
        var plans: [Plan] = []
        var scalars: [ChannelLayout.Entry] = []
        for e in layout.entries {
            switch e.role.encoding {
            case .sRGB: plans.append(Plan(roles: [e.role], sources: [e.firstOutput, e.firstOutput + 1, e.firstOutput + 2],
                                          format: codec == .bc ? .bc7 : .astc, unitVector: false))
            case .unitVector: plans.append(Plan(roles: [e.role], sources: [e.firstOutput, e.firstOutput + 1],
                                                format: codec == .bc ? .bc5 : .astc, unitVector: true))
            case .linear: scalars.append(e)
            }
        }
        for group in stride(from: 0, to: scalars.count, by: 3).map({ Array(scalars[$0..<min($0 + 3, scalars.count)]) }) {
            let format: Format = codec == .astc4x4 ? .astc : (group.count == 3 ? .bc7 : group.count == 2 ? .bc5 : .bc4)
            plans.append(Plan(roles: group.map(\.role), sources: group.map(\.firstOutput), format: format, unitVector: false))
        }

        var decodedChain: [[Float]] = chain.map { [Float](repeating: 0, count: $0.texels.count) }
        var textures: [Texture] = []
        for plan in plans {
            var bytes = 0
            for (m, level) in chain.enumerated() {
                let n = level.size, count = n * n
                var rgba = [Float](repeating: 0, count: count * 4)
                for i in 0..<count {
                    for (slot, src) in plan.sources.enumerated() { rgba[i * 4 + slot] = level.texels[i * o + src] }
                    if plan.sources.count == 1 { rgba[i * 4 + 1] = rgba[i * 4]; rgba[i * 4 + 2] = rgba[i * 4] }
                    rgba[i * 4 + 3] = 1
                }
                let decoded = try roundTrip(rgba: rgba, size: n, format: plan.format)
                bytes += ((n + 3) / 4) * ((n + 3) / 4) * plan.format.bytesPerBlock
                for i in 0..<count {
                    if plan.unitVector {
                        let x = decoded[i * 4] * 2 - 1, y = decoded[i * 4 + 1] * 2 - 1
                        let z = max(0, 1 - x * x - y * y).squareRoot()
                        let base = i * o + plan.sources[0]
                        decodedChain[m][base] = decoded[i * 4]; decodedChain[m][base + 1] = decoded[i * 4 + 1]
                        decodedChain[m][base + 2] = (z + 1) * 0.5
                    } else if plan.roles.count == 1, plan.roles[0].components == 3 {
                        for c in 0..<3 { decodedChain[m][i * o + plan.sources[0] + c] = decoded[i * 4 + c] }
                    } else {
                        for (slot, src) in plan.sources.enumerated() { decodedChain[m][i * o + src] = decoded[i * 4 + slot] }
                    }
                }
            }
            textures.append(Texture(roles: plan.roles, format: plan.format.name, bytes: bytes))
        }
        return BlockCompressionBaseline(codec: codec, textures: textures, report: QualityReport.measure(decoded: decodedChain, against: chain))
    }

    /// Encodes one RGBA texture with ImageIO and decodes it back to floats.
    private static func roundTrip(rgba: [Float], size: Int, format: Format) throws -> [Float] {
        guard let image = TextureImage.makeCGImage(rgba: rgba, width: size, height: size, bitDepth: 8, channels: 3) else {
            throw BaselineError.encode(format.name)
        }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, "org.khronos.ktx" as CFString, 1, nil) else { throw BaselineError.encode(format.name) }
        CGImageDestinationAddImage(dest, image, format.options as CFDictionary)
        guard CGImageDestinationFinalize(dest), let source = CGImageSourceCreateWithData(data, nil),
              let back = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw BaselineError.encode(format.name) }
        // Read back in the encoded image's sRGB space so stored values come through unchanged.
        var out = [UInt8](repeating: 0, count: size * size * 4)
        let space = CGColorSpace(name: CGColorSpace.sRGB)!
        out.withUnsafeMutableBytes { buffer in
            let ctx = CGContext(data: buffer.baseAddress, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
                                space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
            ctx.setBlendMode(.copy)
            ctx.interpolationQuality = .none
            ctx.draw(back, in: CGRect(x: 0, y: 0, width: size, height: size))
        }
        return out.map { Float($0) / 255 }
    }
}
