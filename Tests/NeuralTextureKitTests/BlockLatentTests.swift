import CReferenceDecoder
import Foundation
import Metal
@testable import NeuralTextureKit
import Testing

/// Short, deterministic block-latent exports of the shared synthetic model.
enum BlockExports {
    static func settings(_ codec: LatentCodec, steps: Int = 1200) -> BlockLatentSettings {
        var s = BlockLatentSettings()
        s.codec = codec; s.steps = steps; s.batch = 2048; s.hiddenWidth = 64; s.seed = 4
        return s
    }
    static let bc5 = try! BlockLatentExporter.export(Trained.model, target: Trained.target, settings: settings(.bc5))
    static let rgba8 = try! BlockLatentExporter.export(Trained.model, target: Trained.target, settings: settings(.rgba8))
}

@Suite struct BC5CodecTests {
    @Test func decodesAKnownBlock() {
        // Eight-value mode (r0 > r1): indices 0...7 in texels 0...7, then 7...0.
        var bits: UInt64 = 0
        for i in 0..<16 { bits |= UInt64(i < 8 ? i : 15 - i) << (3 * UInt64(i)) }
        var block: [UInt8] = [210, 35] + (0..<6).map { UInt8(truncatingIfNeeded: bits >> (8 * UInt64($0))) }
        var out = [Float](repeating: 0, count: 16)
        block.withUnsafeMutableBufferPointer { b in out.withUnsafeMutableBufferPointer { BC5Codec.decodeBC4(b.baseAddress!, into: $0.baseAddress!) } }
        #expect(out[0] == Float(210) / 255 && out[1] == Float(35) / 255)
        #expect(out[2] == Float(6 * 210 + 35) / Float(7 * 255))
        #expect(out[7] == Float(210 + 6 * 35) / Float(7 * 255))
        #expect(out[15] == out[0] && out[8] == out[7])
        // Six-value mode (r0 <= r1) has exact 0 and 1 at indices 6 and 7.
        block[0] = 35; block[1] = 210
        block.withUnsafeMutableBufferPointer { b in out.withUnsafeMutableBufferPointer { BC5Codec.decodeBC4(b.baseAddress!, into: $0.baseAddress!) } }
        #expect(out[6] == 0 && out[7] == 1)
        #expect(out[2] == Float(4 * 35 + 210) / Float(5 * 255))
    }

    @Test func roundTripsSmoothDataClosely() {
        let n = 32
        var rg = [UInt8](repeating: 0, count: n * n * 2)
        for y in 0..<n { for x in 0..<n {
            rg[(y * n + x) * 2] = UInt8(x * 3 + y)
            rg[(y * n + x) * 2 + 1] = UInt8(100 + x + 2 * y)
        } }
        let decoded = BC5Codec.decode(BC5Codec.encode(rg: rg, extent: n), extent: n)
        let worst = zip(rg, decoded).map { abs(Float($0) / 255 - $1) }.max()!
        // A block spans at most 12 levels here, so eight palette entries keep every texel within 1 level.
        #expect(worst <= 1.0 / 255 + 1e-6, "worst error \(worst * 255) levels")
    }

    @Test(arguments: [1, 2, 4])
    func smallLevelsKeepTwoValuesExactly(extent: Int) {
        let rg = (0..<extent * extent * 2).map { UInt8($0 % 2 == 0 ? ($0 / 2 % 2 == 0 ? 17 : 240) : 99) }
        let decoded = BC5Codec.decode(BC5Codec.encode(rg: rg, extent: extent), extent: extent)
        #expect(decoded == rg.map { Float($0) / 255 })
        #expect(BC5Codec.levelBytes(extent: extent) == 16)
    }
}

@Suite struct BlockLatentFormatTests {
    @Test(arguments: [LatentCodec.bc5, .rgba8])
    func containerRoundTripsExactly(codec: LatentCodec) throws {
        let model = codec == .bc5 ? BlockExports.bc5.model : BlockExports.rgba8.model
        let file = BlockLatentFormat.encode(model)
        let back = try BlockLatentFormat.decode(file)
        #expect(BlockLatentFormat.encode(back) == file)
        #expect(back.codec == codec && back.layout == model.layout && back.hiddenWidth == 64 && back.layers.count == 2)
        for (mip, x, y) in [(0, 0, 0), (0, 41, 17), (1, 5, 30), (2, 15, 15)] {
            #expect(back.decodeTexel(mip: mip, x: x, y: y) == model.decodeTexel(mip: mip, x: x, y: y))
        }
        #expect(model.payloadBytes < file.count && file.count < model.payloadBytes + 512)
    }

    @Test func bc5HalvesTheLatentBytes() {
        let bc5 = BlockExports.bc5.model, rgba8 = BlockExports.rgba8.model
        let latent = { (m: BlockLatentModel) in m.levels.reduce(0) { $0 + $1.reduce(0) { $0 + $1.count } } }
        #expect(latent(bc5) * 2 >= latent(rgba8) && Double(latent(bc5)) < 0.6 * Double(latent(rgba8)))
        #expect(bc5.bitsPerTexel < Trained.model.bitsPerTexel)
    }

    @Test func rejectsMalformedContainers() {
        var file = BlockLatentFormat.encode(BlockExports.bc5.model)
        #expect(throws: BlockLatentFormat.ReadError.notNTEXBC) { try BlockLatentFormat.decode(Trained.file) }
        #expect(throws: BlockLatentFormat.ReadError.notNTEXBC) { try BlockLatentFormat.decode(file.prefix(40)) }
        file[file.count / 2] ^= 0x5A
        #expect(throws: BlockLatentFormat.ReadError.checksum) { try BlockLatentFormat.decode(file) }
    }

    @Test func cHeaderMatchesSwiftDecoder() {
        for model in [BlockExports.bc5.model, BlockExports.rgba8.model] {
            let file = BlockLatentFormat.encode(model), o = model.outputs
            file.withUnsafeBytes { raw in
                let aligned = UnsafeMutableRawPointer.allocate(byteCount: raw.count, alignment: 16)
                defer { aligned.deallocate() }
                aligned.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
                var out = [Float](repeating: 0, count: 64)
                for (mip, x, y) in [(0, 0, 0), (0, 33, 12), (0, 63, 63), (1, 7, 30), (2, 15, 0)] {
                    #expect(ntexbc_test_decode_texel(aligned, raw.count, UInt32(mip), UInt32(x), UInt32(y), &out) == 0)
                    let swift = model.decodeTexel(mip: mip, x: x, y: y)
                    for k in 0..<o { #expect(abs(out[k] - swift[k]) < 2e-5, "\(model.codec) mip \(mip) (\(x), \(y)) output \(k)") }
                }
                let u: Float = 0.5 / 32 + 3.0 / 32, v: Float = 0.5 / 32 + 20.0 / 32
                #expect(ntexbc_test_sample(aligned, raw.count, u, v, 1, &out) == 0)
                let mip1 = model.decodeTexel(mip: 1, x: 3, y: 20)
                for k in 0..<o { #expect(abs(out[k] - mip1[k]) < 2e-5) }
            }
        }
    }
}

@Suite struct BlockLatentExportTests {
    @Test func exportIsDeterministic() throws {
        let again = try BlockLatentExporter.export(Trained.model, target: Trained.target, settings: BlockExports.settings(.bc5))
        #expect(BlockLatentFormat.encode(again.model) == BlockLatentFormat.encode(BlockExports.bc5.model))
    }

    @Test func batchedDecodeMatchesScalarDecode() {
        let model = BlockExports.bc5.model
        let mip = model.decodeMip(1), extent = model.size >> 1
        for (x, y) in [(0, 0), (9, 21), (31, 31)] {
            let scalar = model.decodeTexel(mip: 1, x: x, y: y)
            for o in 0..<model.outputs { #expect(abs(mip[(y * extent + x) * model.outputs + o] - scalar[o]) < 1e-4) }
        }
    }

    /// An Apple silicon texture unit interpolates BC5 palettes with 6-bit weights (see BC5Codec.Interpolation).
    /// The decoder is fitted to exactly decoded latents; fed the texture unit's values instead it loses
    /// nothing measurable (39.03 dB exact against 39.06 dB on this fixture). CPU only.
    @Test func textureUnitInterpolationDoesNotCostQuality() {
        let chain = Trained.target.mipChain(), model = BlockExports.bc5.model
        let exact = QualityReport.measure(decoded: model.decodeChain(), against: chain).meanPSNR(mip: 0)
        let unit = QualityReport.measure(decoded: model.decodingBC5(with: .sixBitWeights).decodeChain(), against: chain).meanPSNR(mip: 0)
        print("BC5RULE decode=exact \(exact) dB; decode=sixBitWeights \(unit) dB")
        #expect(exact == BlockExports.bc5.report.meanPSNR(mip: 0))
        #expect(abs(unit - exact) < 0.25)
        #expect(BlockExports.rgba8.model.decodingBC5(with: .sixBitWeights).grids == BlockExports.rgba8.model.grids)
    }

    /// The two palette rules agree on the endpoints and constants and differ by at most 1.71/255 between.
    @Test func sixBitWeightsStayWithinTheMeasuredBound() {
        var worst: Float = 0
        for r0 in 0..<256 { for r1 in 0..<256 { for k in 0..<8 {
            let d = abs(BC5Codec.paletteValue(r0, r1, k) - BC5Codec.paletteValue(r0, r1, k, interpolation: .sixBitWeights)) * 255
            if k < 2 || (r0 <= r1 && k >= 6) { #expect(d == 0) }
            worst = max(worst, d)
        } } }
        #expect(worst > 1.70 && worst < 1.72, "max difference \(worst)/255")
    }

    /// The one-hidden-layer decoder stays close to the two-layer .ntex model. This smooth synthetic
    /// material sits at 43 dB, where BC5's latent error shows most (39 dB after a 1,200-step export); on
    /// the WornPanels sample the BC5 export matches the .ntex model (see BenchmarkTests).
    @Test func qualityStaysCloseToTheSourceModel() {
        let source = QualityReport.measure(model: Trained.model, against: Trained.target).meanPSNR(mip: 0)
        let bc5 = BlockExports.bc5.report.meanPSNR(mip: 0), rgba8 = BlockExports.rgba8.report.meanPSNR(mip: 0)
        #expect(bc5 > source - 5.5, "BC5 \(bc5) dB vs .ntex \(source) dB")
        #expect(rgba8 > source - 3, "RGBA8 \(rgba8) dB vs .ntex \(source) dB")
    }

    @Test func rejectsAMismatchedMaterial() {
        #expect(throws: TrainingError.self) {
            try BlockLatentExporter.export(Trained.model, target: syntheticMaterial(size: 32), settings: BlockExports.settings(.bc5, steps: 10))
        }
    }

    /// The Metal decoder (exact and sampled paths) against the Swift reference. GPU: run under the lock.
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil && ProcessInfo.processInfo.environment["NTEX_SKIP_GPU"] == nil))
    func metalShaderMatchesSwiftDecoder() throws {
        let device = MTLCreateSystemDefaultDevice()!
        for model in [BlockExports.bc5.model, BlockExports.rgba8.model] where model.codec == .rgba8 || device.supportsBCTextureCompression {
            let library = try device.makeLibrary(source: try ReferenceDecoder.source("ntexbc_decode.metal"), options: nil)
            // read() returns the texture unit's own BC5 decode, so the reference uses the rule this device follows.
            let rule = try #require(try BC5Codec.Interpolation.probe(device: device), "unknown BC5 rule on \(device.name)")
            let deviceModel = model.decodingBC5(with: rule)
            let file = BlockLatentFormat.encode(model)
            let textures = try model.makeTextures(device: device)
            let fileBuffer = file.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: file.count)! }
            let params = model.gpuParams()
            let paramsBuffer = params.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: params.count)! }
            let queue = device.makeCommandQueue()!
            for (kernel, tolerance) in [("ntexbc_decode_mip", Float(2e-3)), ("ntexbc_decode_mip_sampled", Float(3e-2))] {
                let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: kernel)!)
                for mip in 0..<model.mips {
                    let extent = model.size >> mip, count = extent * extent * model.outputs
                    let out = device.makeBuffer(length: count * 4, options: .storageModeShared)!
                    var m = UInt32(mip)
                    let commands = queue.makeCommandBuffer()!, encoder = commands.makeComputeCommandEncoder()!
                    encoder.setComputePipelineState(pipeline)
                    encoder.setTextures(textures, range: 0..<textures.count)
                    encoder.setBuffer(fileBuffer, offset: 0, index: 0); encoder.setBuffer(paramsBuffer, offset: 0, index: 1)
                    encoder.setBytes(&m, length: 4, index: 2); encoder.setBuffer(out, offset: 0, index: 3)
                    encoder.dispatchThreads(MTLSize(width: extent, height: extent, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
                    encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
                    let gpu = UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: Float.self), count: count)
                    for (x, y) in [(0, 0), (extent / 3, extent - 1), (extent - 1, extent / 2)] {
                        let reference = deviceModel.decodeTexel(mip: mip, x: x, y: y)
                        for o in 0..<model.outputs {
                            #expect(abs(gpu[(y * extent + x) * model.outputs + o] - reference[o]) < tolerance, "\(kernel) \(model.codec) mip \(mip)")
                        }
                    }
                }
            }
        }
    }
}
