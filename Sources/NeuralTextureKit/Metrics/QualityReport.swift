import Foundation

/// Error of one role at one mip, measured in the stored [0, 1] domain with decoded values clamped.
public struct ChannelError: Codable, Sendable, Hashable {
    public var psnr: Double
    public var meanAbsolute: Double
    public var maxAbsolute: Double
    /// Mean angle in degrees between decoded and source vectors (unit-vector roles only).
    public var angleDegrees: Double?
}

public struct QualityReport: Codable, Sendable {
    /// `[mip][role]`.
    public var mips: [[ChannelRole: ChannelError]]
    public var roles: [ChannelRole]

    public func error(_ role: ChannelRole, mip: Int = 0) -> ChannelError? { mips.indices.contains(mip) ? mips[mip][role] : nil }

    /// Mean PSNR over the roles of one mip.
    public func meanPSNR(mip: Int = 0) -> Double {
        let values = roles.compactMap { mips[mip][$0]?.psnr }
        return values.isEmpty ? 0 : values.reduce(0, +) / Double(values.count)
    }

    /// Compares decoded values `[texels][outputs]` per mip against the source mip chain.
    public static func measure(decoded: [[Float]], against chain: [MaterialTarget]) -> QualityReport {
        let layout = chain[0].layout
        var mips: [[ChannelRole: ChannelError]] = []
        for (m, source) in chain.enumerated() where m < decoded.count {
            mips.append(measure(decoded: decoded[m], source: source.texels, layout: layout, texels: source.size * source.size))
        }
        return QualityReport(mips: mips, roles: layout.roles)
    }

    public static func measure(model: NeuralTextureModel, against target: MaterialTarget) -> QualityReport {
        let chain = target.mipChain()
        return measure(decoded: (0..<model.mips).map { model.decodeMip($0) }, against: chain)
    }

    static func measure(decoded: [Float], source: [Float], layout: ChannelLayout, texels: Int) -> [ChannelRole: ChannelError] {
        let o = layout.outputs
        var result: [ChannelRole: ChannelError] = [:]
        for e in layout.entries {
            var se = 0.0, ae = 0.0, mx = 0.0, angle = 0.0
            for i in 0..<texels {
                let base = i * o + e.firstOutput
                for c in 0..<e.components {
                    let err = Double(min(max(decoded[base + c], 0), 1)) - Double(source[base + c])
                    se += err * err; ae += abs(err); mx = max(mx, abs(err))
                }
                if e.role.encoding == .unitVector {
                    var dot = 0.0, la = 0.0, lb = 0.0
                    for c in 0..<3 {
                        let a = 2 * Double(min(max(decoded[base + c], 0), 1)) - 1, b = 2 * Double(source[base + c]) - 1
                        dot += a * b; la += a * a; lb += b * b
                    }
                    if la > 0, lb > 0 { angle += acos(min(max(dot / (la * lb).squareRoot(), -1), 1)) * 180 / .pi }
                }
            }
            let n = Double(texels * e.components)
            let mse = se / n
            result[e.role] = ChannelError(psnr: mse > 0 ? 10 * log10(1 / mse) : 99, meanAbsolute: ae / n, maxAbsolute: mx,
                                          angleDegrees: e.role.encoding == .unitVector ? angle / Double(texels) : nil)
        }
        return result
    }
}
