import Foundation
import Metal
@testable import NeuralTextureKit
import Testing

/// What the GPU's texture unit returns for BC5 (`bc5_rgUnorm`) texels, against the `.ntexbc` reference
/// decode (an exact f32 fraction of the endpoints) and candidate hardware rules. Diagnostic, GPU only:
///
///     swift test -c release -Xswiftc -enable-testing --filter BC5HardwareDiagnosticTests
///
/// Prints `BC5DIAG` lines: the max and histogram of |gpu - reference| in units of 1/255, and for each
/// candidate rule how many texels it reproduces exactly. Fails only when no candidate explains every texel.
@Suite(.serialized) struct BC5HardwareDiagnosticTests {
    /// A candidate rule: the value of palette index k (0...7) for endpoints r0, r1.
    struct Rule: Sendable { var name: String; var value: @Sendable (_ r0: Int, _ r1: Int, _ k: Int) -> Float }

    /// Interpolation weight j/7 (eight-value mode) or j/5 (six-value mode) for index k >= 2.
    static func fraction(_ r0: Int, _ r1: Int, _ k: Int) -> (num: Int, den: Int)? {
        if k < 2 { return nil }
        if r0 > r1 { return ((8 - k) * r0 + (k - 1) * r1, 7) }
        if k >= 6 { return nil }
        return ((6 - k) * r0 + (k - 1) * r1, 5)
    }
    static func endpointsOrConstants(_ r0: Int, _ r1: Int, _ k: Int) -> Float? {
        if k == 0 { return Float(r0) / 255 }
        if k == 1 { return Float(r1) / 255 }
        if r0 <= r1 && k == 6 { return 0 }
        if r0 <= r1 && k == 7 { return 1 }
        return nil
    }
    /// BC7-style 6-bit weights: 3-bit {0, 9, 18, 27, 37, 46, 55, 64}; for fifths round(64 j / 5).
    static func bc7Weight(_ r0: Int, _ r1: Int, _ k: Int) -> Int {
        let j = k - 1
        return r0 > r1 ? [0, 9, 18, 27, 37, 46, 55, 64][j] : [0, 13, 26, 38, 51, 64][j]
    }

    static let rules: [Rule] = [
        Rule(name: "reference-f32") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let f = fraction(r0, r1, k)!; return Float(f.num) / Float(f.den * 255) }()
        },
        Rule(name: "unorm8-round") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let f = fraction(r0, r1, k)!; return Float((f.num + f.den / 2) / f.den) / 255 }()
        },
        Rule(name: "unorm8-trunc") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let f = fraction(r0, r1, k)!; return Float(f.num / f.den) / 255 }()
        },
        Rule(name: "unorm16-round") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let f = fraction(r0, r1, k)!
                return Float((f.num * 65535 * 2 + f.den * 255) / (2 * f.den * 255)) / 65535 }()
        },
        Rule(name: "f16-of-reference") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let f = fraction(r0, r1, k)!; return Float(Float16(Float(f.num) / Float(f.den * 255))) }()
        },
        Rule(name: "bc7-weights-round") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let w = bc7Weight(r0, r1, k); return Float(((64 - w) * r0 + w * r1 + 32) >> 6) / 255 }()
        },
        Rule(name: "bc7-weights-trunc") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let w = bc7Weight(r0, r1, k); return Float(((64 - w) * r0 + w * r1) >> 6) / 255 }()
        },
        // 6-bit weights with the sum kept at full precision (no rounding back to 8 bits).
        Rule(name: "weights64-unrounded") { r0, r1, k in
            endpointsOrConstants(r0, r1, k) ?? { let w = bc7Weight(r0, r1, k); return Float((64 - w) * r0 + w * r1) / (64 * 255) }()
        },
    ]

    static let kernelSource = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void read_rg(texture2d<float, access::read> t [[texture(0)]], device float2 *out [[buffer(0)]],
                        constant uint &lod [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
        uint w = t.get_width(lod), h = t.get_height(lod);
        if (g.x >= w || g.y >= h) return;
        out[g.y * w + g.x] = t.read(g, lod).rg;
    }
    """

    /// Every (r0, r1) endpoint pair, every index, in both modes: 32,768 blocks (R carries pair 2b, G pair
    /// 2b + 1); texels 0...7 use indices 0...7 and texels 8...15 use 7...0.
    static func exhaustiveBlocks() -> (bytes: [UInt8], width: Int, height: Int, pairs: [(Int, Int)]) {
        var bits: UInt64 = 0
        for i in 0..<16 { bits |= UInt64(i < 8 ? i : 15 - i) << (3 * UInt64(i)) }
        let indexBytes = (0..<6).map { UInt8(truncatingIfNeeded: bits >> (8 * UInt64($0))) }
        let pairs = (0..<65536).map { ($0 >> 8, $0 & 255) }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(32768 * 16)
        for b in 0..<32768 {
            for p in [pairs[2 * b], pairs[2 * b + 1]] { bytes += [UInt8(p.0), UInt8(p.1)] + indexBytes }
        }
        return (bytes, 256 * 4, 128 * 4, pairs)
    }

    struct Tally {
        var histogram = [Int: Int](), maxSteps: Float = 0, texels = 0
        var matches = [String: Int]()
        var firstMiss = [String: String]()
        mutating func add(gpu: Float, r0: Int, r1: Int, k: Int) {
            texels += 1
            let reference = BC5HardwareDiagnosticTests.rules[0].value(r0, r1, k)
            let steps = abs(gpu - reference) * 255
            maxSteps = max(maxSteps, steps)
            histogram[Int((steps * 100).rounded()), default: 0] += 1   // hundredths of 1/255
            for rule in BC5HardwareDiagnosticTests.rules {
                let v = rule.value(r0, r1, k)
                if abs(v - gpu) <= 1e-7 { matches[rule.name, default: 0] += 1 }
                else if firstMiss[rule.name] == nil { firstMiss[rule.name] = "r0=\(r0) r1=\(r1) k=\(k) gpu=\(gpu * 255)/255 rule=\(v * 255)/255" }
            }
        }
        func report(_ label: String) {
            print("BC5DIAG \(label): texels=\(texels) max|gpu-ref|=\(String(format: "%.4f", maxSteps))/255")
            let bins = histogram.sorted { $0.key < $1.key }.map { "\(String(format: "%.2f", Double($0.key) / 100)):\($0.value)" }
            print("BC5DIAG \(label) histogram (|diff| in 1/255 : texels) \(bins.joined(separator: " "))")
            for rule in BC5HardwareDiagnosticTests.rules {
                let n = matches[rule.name] ?? 0
                print("BC5DIAG \(label) rule \(rule.name): \(n)/\(texels)\(n == texels ? " EXPLAINS ALL" : " first miss \(firstMiss[rule.name] ?? "")")")
            }
        }
        var explainingRules: [String] { BC5HardwareDiagnosticTests.rules.map(\.name).filter { matches[$0] == texels } }
    }

    static func read(_ texture: MTLTexture, level: Int, device: MTLDevice, pipeline: MTLComputePipelineState, queue: MTLCommandQueue) -> [SIMD2<Float>] {
        let w = max(1, texture.width >> level), h = max(1, texture.height >> level)
        let out = device.makeBuffer(length: w * h * 8, options: .storageModeShared)!
        var lod = UInt32(level)
        let commands = queue.makeCommandBuffer()!, encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0); encoder.setBuffer(out, offset: 0, index: 0); encoder.setBytes(&lod, length: 4, index: 1)
        encoder.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        return Array(UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: SIMD2<Float>.self), count: w * h))
    }

    /// Endpoints and index of texel (x, y) of a BC5 level, channel c.
    static func texelCode(_ bytes: [UInt8], extent: Int, x: Int, y: Int, channel c: Int) -> (Int, Int, Int) {
        let blocks = (extent + 3) / 4, at = ((y / 4) * blocks + x / 4) * 16 + c * 8
        var bits: UInt64 = 0
        for k in 0..<6 { bits |= UInt64(bytes[at + 2 + k]) << (8 * UInt64(k)) }
        let i = (y % 4) * 4 + x % 4
        return (Int(bytes[at]), Int(bytes[at + 1]), Int((bits >> (3 * UInt64(i))) & 7))
    }

    @Test(.enabled(if: gpuTestsEnabled))
    func textureUnitRule() throws {
        let device = MTLCreateSystemDefaultDevice()!
        guard device.supportsBCTextureCompression else { print("BC5DIAG no BC support on \(device.name)"); return }
        print("BC5DIAG device \(device.name)")
        let library = try device.makeLibrary(source: Self.kernelSource, options: nil)
        let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "read_rg")!)
        let queue = device.makeCommandQueue()!

        // 1. Exhaustive: every endpoint pair and index.
        let (bytes, width, height, _) = Self.exhaustiveBlocks()
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bc5_rgUnorm, width: width, height: height, mipmapped: false)
        descriptor.usage = .shaderRead; descriptor.storageMode = .shared
        let texture = device.makeTexture(descriptor: descriptor)!
        bytes.withUnsafeBytes { texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: (width / 4) * 16) }
        let gpu = Self.read(texture, level: 0, device: device, pipeline: pipeline, queue: queue)
        var exhaustive = Tally()
        for y in 0..<height { for x in 0..<width { for c in 0..<2 {
            let (r0, r1, k) = Self.texelCode(bytes, extent: width, x: x, y: y, channel: c)
            exhaustive.add(gpu: gpu[y * width + x][c], r0: r0, r1: r1, k: k)
        } } }
        exhaustive.report("exhaustive")

        // 2. The BC5 export fixture's latent textures, every level.
        let model = BlockExports.bc5.model
        var fixture = Tally()
        for (t, tex) in try model.makeTextures(device: device).enumerated() {
            for (level, levelBytes) in model.levels[t].enumerated() {
                let extent = max(1, tex.width >> level), values = Self.read(tex, level: level, device: device, pipeline: pipeline, queue: queue)
                for y in 0..<extent { for x in 0..<extent { for c in 0..<2 {
                    let (r0, r1, k) = Self.texelCode(levelBytes, extent: extent, x: x, y: y, channel: c)
                    fixture.add(gpu: values[y * extent + x][c], r0: r0, r1: r1, k: k)
                } } }
            }
        }
        fixture.report("fixture")

        let explaining = Set(exhaustive.explainingRules).intersection(fixture.explainingRules)
        print("BC5DIAG verdict: \(explaining.isEmpty ? "no candidate rule explains every texel" : "explained by \(explaining.sorted())")")
        if explaining.isEmpty { Issue.record("no candidate BC4 rule explains the texture unit's output; see the BC5DIAG lines") }
    }
}
