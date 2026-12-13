import Foundation

/// BC4 / BC5 (RGTC) blocks, as GPUs sample them: a deterministic encoder and the exact reference decoder.
///
/// A BC4 block covers 4 x 4 texels of one 8-bit channel in 8 bytes: two endpoints `r0`, `r1` and
/// sixteen 3-bit indices (texel i = y * 4 + x at bits 3i ..< 3i + 3 of the little-endian 48-bit field
/// in bytes 2 ..< 8). A BC5 block is two BC4 blocks, R then G. Decoded values are unorm floats:
///
///     r0 > r1:  index 0 -> r0, 1 -> r1, k = 2...7 -> ((8 - k) r0 + (k - 1) r1) / 7
///     r0 <= r1: index 0 -> r0, 1 -> r1, k = 2...5 -> ((6 - k) r0 + (k - 1) r1) / 5, 6 -> 0, 7 -> 255
///     value = numerator / (denominator * 255), one float division of exact integers
///
/// so the Swift and C reference paths agree bit for bit. A GPU's texture unit may interpolate the palette
/// at its own precision: `Interpolation.sixBitWeights` is the rule measured on Apple silicon (M5), where
/// every interpolated entry differs from the exact fraction by up to 1.71/255.
public enum BC5Codec {
    public static let blockBytes = 16

    /// How interpolated palette entries (index 2 and up) are computed.
    public enum Interpolation: String, Sendable, CaseIterable {
        /// Exact sevenths and fifths: the `.ntexbc` reference.
        case exact
        /// 6-bit weights, the sum kept unrounded: `((64 - w) r0 + w r1) / (64 * 255)` with
        /// w = {9, 18, 27, 37, 46, 55} for sevenths and {13, 26, 38, 51} for fifths.
        case sixBitWeights
    }
    private static let seventhWeights = [9, 18, 27, 37, 46, 55], fifthWeights = [13, 26, 38, 51]

    /// The unorm value of palette entry `index` for endpoints (r0, r1).
    @inline(__always) public static func paletteValue(_ r0: Int, _ r1: Int, _ index: Int,
                                                      interpolation: Interpolation = .exact) -> Float {
        switch index {
        case 0: return Float(r0) / 255
        case 1: return Float(r1) / 255
        default:
            if r0 <= r1 && index == 6 { return 0 }
            if r0 <= r1 && index == 7 { return 1 }
            if interpolation == .sixBitWeights {
                let w = r0 > r1 ? seventhWeights[index - 2] : fifthWeights[index - 2]
                return Float((64 - w) * r0 + w * r1) / Float(64 * 255)
            }
            if r0 > r1 { return Float((8 - index) * r0 + (index - 1) * r1) / Float(7 * 255) }
            return Float((6 - index) * r0 + (index - 1) * r1) / Float(5 * 255)
        }
    }

    /// Decodes one 8-byte BC4 block into 16 unorm values (row-major in the block).
    @inline(__always) public static func decodeBC4(_ block: UnsafePointer<UInt8>, into out: UnsafeMutablePointer<Float>,
                                                   interpolation: Interpolation = .exact) {
        let r0 = Int(block[0]), r1 = Int(block[1])
        var bits: UInt64 = 0
        for k in 0..<6 { bits |= UInt64(block[2 + k]) << (8 * k) }
        for i in 0..<16 { out[i] = paletteValue(r0, r1, Int((bits >> (3 * UInt64(i))) & 7), interpolation: interpolation) }
    }

    /// Encodes 16 values (row-major in the block) as one BC4 block. Tries both palette modes with the
    /// endpoints at, or one step inside, the block's range and keeps the lowest squared error (first wins
    /// ties), so the result is deterministic.
    public static func encodeBC4(_ values: UnsafePointer<UInt8>, into block: UnsafeMutablePointer<UInt8>) {
        var lo = 255, hi = 0
        for i in 0..<16 { lo = min(lo, Int(values[i])); hi = max(hi, Int(values[i])) }
        var best: (error: Float, r0: Int, r1: Int, bits: UInt64) = (.infinity, hi, lo, 0)
        var candidates: [(Int, Int)] = []
        for a in 0...1 { for b in 0...1 {
            let h = hi - a, l = lo + b
            if h > l { candidates.append((h, l)) }          // eight-value mode
            if l <= h { candidates.append((l, h)) }          // six-value mode with exact 0 and 1
        } }
        if candidates.isEmpty { candidates.append((hi, lo)) }
        var palette = [Float](repeating: 0, count: 8)
        for (r0, r1) in candidates {
            for k in 0..<8 { palette[k] = paletteValue(r0, r1, k) }
            var error: Float = 0, bits: UInt64 = 0
            for i in 0..<16 {
                let v = Float(values[i]) / 255
                var bestK = 0, bestD = Float.infinity
                for k in 0..<8 { let d = (palette[k] - v) * (palette[k] - v); if d < bestD { bestD = d; bestK = k } }
                error += bestD
                bits |= UInt64(bestK) << (3 * UInt64(i))
            }
            if error < best.error { best = (error, r0, r1, bits) }
        }
        block[0] = UInt8(best.r0); block[1] = UInt8(best.r1)
        for k in 0..<6 { block[2 + k] = UInt8(truncatingIfNeeded: best.bits >> (8 * UInt64(k))) }
    }

    /// Block bytes for a square level of `extent` texels (at least one block).
    public static func levelBytes(extent: Int) -> Int { let b = (extent + 3) / 4; return b * b * blockBytes }

    /// Encodes a square two-channel level (`extent² × 2` bytes, texel-major) as BC5 blocks, row-major.
    /// Levels smaller than a block repeat their edge texels into the block.
    public static func encode(rg: [UInt8], extent: Int) -> [UInt8] {
        let blocks = (extent + 3) / 4
        var out = [UInt8](repeating: 0, count: blocks * blocks * blockBytes)
        rg.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                let s = UncheckedSendable(src.baseAddress!), d = UncheckedSendable(dst.baseAddress!)
                DispatchQueue.concurrentPerform(iterations: blocks) { by in
                    var channel = [UInt8](repeating: 0, count: 16)
                    for bx in 0..<blocks {
                        for c in 0..<2 {
                            for i in 0..<16 {
                                let x = min(bx * 4 + i % 4, extent - 1), y = min(by * 4 + i / 4, extent - 1)
                                channel[i] = s.value[(y * extent + x) * 2 + c]
                            }
                            channel.withUnsafeBufferPointer { encodeBC4($0.baseAddress!, into: d.value + (by * blocks + bx) * blockBytes + c * 8) }
                        }
                    }
                }
            }
        }
        return out
    }

    /// Decodes a square BC5 level to `extent² × 2` unorm floats, texel-major.
    public static func decode(_ blocks: [UInt8], extent: Int, interpolation: Interpolation = .exact) -> [Float] {
        let n = (extent + 3) / 4
        var out = [Float](repeating: 0, count: extent * extent * 2)
        var texels = [Float](repeating: 0, count: 16)
        blocks.withUnsafeBufferPointer { src in
            for by in 0..<n { for bx in 0..<n { for c in 0..<2 {
                texels.withUnsafeMutableBufferPointer { decodeBC4(src.baseAddress! + (by * n + bx) * blockBytes + c * 8, into: $0.baseAddress!, interpolation: interpolation) }
                for i in 0..<16 {
                    let x = bx * 4 + i % 4, y = by * 4 + i / 4
                    if x < extent && y < extent { out[(y * extent + x) * 2 + c] = texels[i] }
                }
            } } }
        }
        return out
    }
}
