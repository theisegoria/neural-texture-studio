import CReferenceDecoder
import Foundation
import Metal
@testable import NeuralTextureKit
import Testing

/// A smooth, tileable, correlated material: a height field drives the normal, AO and roughness;
/// metal follows the height's crests and the albedo mixes paint and metal.
func syntheticMaterial(size n: Int = 64) -> MaterialTarget {
    let tau = 2 * Float.pi
    var height = [Float](repeating: 0, count: n * n)
    for y in 0..<n {
        for x in 0..<n {
            let u = Float(x) / Float(n), v = Float(y) / Float(n)
            height[y * n + x] = 0.5 + 0.22 * sin(tau * u) * cos(tau * v) + 0.12 * sin(tau * 3 * (u + v)) + 0.05 * cos(tau * 7 * u - tau * 2 * v)
        }
    }
    func at(_ x: Int, _ y: Int) -> Float { height[((y + n) % n) * n + (x + n) % n] }
    var maps: [ChannelRole: [Float]] = [:]
    for role in [ChannelRole.albedo, .normal, .roughness, .ambientOcclusion, .height, .metallic] { maps[role] = [Float](repeating: 1, count: n * n * 4) }
    for y in 0..<n {
        for x in 0..<n {
            let i = y * n + x, p = i * 4, h = height[i]
            var nv = SIMD3<Float>(-(at(x + 1, y) - at(x - 1, y)) * 4, (at(x, y + 1) - at(x, y - 1)) * 4, 1)
            nv /= (nv * nv).sum().squareRoot()
            let metal = min(max((h - 0.62) * 8, 0), 1)
            let ao = min(max(0.35 + h, 0), 1)
            let albedo = SIMD3<Float>(0.7, 0.42, 0.2) * (1 - metal) + SIMD3<Float>(0.6, 0.6, 0.62) * metal
            for c in 0..<3 {
                maps[.albedo]![p + c] = albedo[c]
                maps[.normal]![p + c] = (nv[c] + 1) / 2
                maps[.roughness]![p + c] = 0.7 - 0.4 * metal
                maps[.ambientOcclusion]![p + c] = ao
                maps[.height]![p + c] = h
                maps[.metallic]![p + c] = metal
            }
        }
    }
    return MaterialImporter.makeTarget(name: "Synthetic", size: n, maps: maps.mapValues { TextureImage(width: n, height: n, rgba: $0) })
}

func cpuSettings(steps: Int = 1500, seed: UInt64 = 3) -> TrainingSettings {
    var s = TrainingSettings()
    s.backend = .cpu; s.batch = 4096; s.steps = steps; s.seed = seed; s.density = .quality
    return s
}

/// Trains the synthetic material once and shares it between tests.
enum Trained {
    static let target = syntheticMaterial()
    static let model: NeuralTextureModel = try! NeuralTextureTrainer(target: target, settings: cpuSettings(steps: 2500)).train()
    static let file = NTEXFormat.encode(model)
}

@Suite struct ChannelDetectionTests {
    @Test(arguments: [
        ("Rock_BaseColor.png", ChannelRole.albedo), ("rock_albedo.tif", .albedo), ("T_Rock_D.png", nil),
        ("Rock_Normal_GL.png", .normal), ("rock_normaldx.exr", .normal), ("Rock_nrm.png", .normal), ("rock_n.png", .normal),
        ("Rock_Roughness.png", .roughness), ("rock_rough.png", .roughness), ("Rock_AO.png", .ambientOcclusion),
        ("Rock_AmbientOcclusion.png", .ambientOcclusion), ("rock_occlusion.png", .ambientOcclusion),
        ("Rock_Height.png", .height), ("Rock_Displacement.exr", .height), ("Rock_Metallic.png", .metallic),
        ("rock_metalness.png", .metallic), ("Rock_Emissive.png", .emissive), ("Rock_Emission.png", .emissive),
        ("Rock_BentNormal.png", .bentNormal), ("rock_bent_normal.png", .bentNormal), ("Rock_Cavity.png", .cavity),
    ] as [(String, ChannelRole?)])
    func guessesRoles(name: String, role: ChannelRole?) {
        #expect(ChannelDetection.role(forFileName: name) == role, "\(name)")
    }

    @Test func detectsDirectXNormals() {
        #expect(ChannelDetection.looksDirectX("Rock_Normal_DX.png"))
        #expect(!ChannelDetection.looksDirectX("Rock_Normal_GL.png"))
    }

    @Test func layoutIsCanonical() {
        let layout = ChannelLayout(roles: [.height, .albedo, .normal])
        #expect(layout.roles == [.albedo, .normal, .height])
        #expect(layout.outputs == 7)
        #expect(layout.entry(for: .height)?.firstOutput == 6)
    }
}

@Suite struct ImageIOTests {
    @Test func sixteenBitPNGRoundTrips() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "ntex-io-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let n = 32
        var rgba = [Float](repeating: 1, count: n * n * 4)
        for i in 0..<n * n { rgba[i * 4] = Float(i * 61 % 65536) / 65535 }
        let url = folder.appending(path: "h.png")
        try TextureImage.writePNG(rgba: rgba, width: n, height: n, to: url, bitDepth: 16, channels: 1)
        let back = try TextureImage.load(url)
        #expect(back.width == n && back.sourceBitDepth == 16)
        for i in 0..<n * n { #expect(abs(back.rgba[i * 4] - rgba[i * 4]) < 1.0 / 65535 + 1e-6) }
    }

    @Test func eightBitColourIsNotColourManaged() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "ntex-io-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let n = 16
        let rgba = (0..<n * n * 4).map { i in i % 4 == 3 ? 1 : Float((i * 37) % 256) / 255 }
        let url = folder.appending(path: "c.png")
        try TextureImage.writePNG(rgba: rgba, width: n, height: n, to: url, bitDepth: 8, channels: 3)
        let back = try TextureImage.load(url)
        for i in 0..<n * n * 4 where i % 4 != 3 { #expect(abs(back.rgba[i] - rgba[i]) < 0.5 / 255) }
    }

    @Test func demoFolderImportsAllRoles() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "ntex-demo-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        try DemoMaterial.write(to: folder, size: 64)
        let sources = try ChannelDetection.scan(folder: folder)
        #expect(Set(sources.compactMap(\.role)) == Set(ChannelRole.allCases).subtracting([.opacity]))  // the demo is opaque
        let target = try MaterialImporter.makeTarget(name: "Demo", sources: sources)
        let expected = DemoMaterial.target(size: 64)
        #expect(target.layout == expected.layout && target.size == 64)
        var worst: Float = 0
        for (a, b) in zip(target.texels, expected.texels) { worst = max(worst, abs(a - b)) }
        // Unit vectors are renormalized after 8-bit storage on both paths; everything else is exact.
        #expect(worst < 1e-5)
    }
}

@Suite(.serialized) struct CompressionTests {
    @Test func meetsErrorBoundsOnSyntheticMaterial() {
        let report = QualityReport.measure(model: Trained.model, against: Trained.target)
        let mip0 = report.mips[0]
        #expect(report.meanPSNR() > 40, "mean mip-0 PSNR \(report.meanPSNR())")
        for role in report.roles { #expect(mip0[role]!.psnr > 34, "\(role) \(mip0[role]!.psnr) dB") }
        #expect(mip0[.normal]!.angleDegrees! < 1.5, "normal error \(mip0[.normal]!.angleDegrees!)°")
        for m in 1..<report.mips.count {
            // Regression floors: the 7-cycle term is near Nyquist at 16 x 16, so coarse mips carry more
            // detail per texel and also get fewer (texel-balanced) samples.
            #expect(report.meanPSNR(mip: m) > (m == 1 ? 35 : 29), "mip \(m): \(report.roles.map { "\($0.rawValue) \(report.mips[m][$0]!.psnr)" })")
        }
        // Smaller than the conventional chain: BC7 colour + BC5 normal + BC7 packed scalars + BC4 metal.
        let n = Trained.target.size, chain = (0..<Trained.model.mips).reduce(0) { $0 + (n >> $1) * (n >> $1) }
        #expect(Trained.model.payloadBytes < chain * 7 / 2)
    }

    @Test func trainingIsDeterministic() throws {
        let target = syntheticMaterial(size: 32)
        let a = NTEXFormat.encode(try NeuralTextureTrainer(target: target, settings: cpuSettings(steps: 300, seed: 9)).train())
        let b = NTEXFormat.encode(try NeuralTextureTrainer(target: target, settings: cpuSettings(steps: 300, seed: 9)).train())
        let c = NTEXFormat.encode(try NeuralTextureTrainer(target: target, settings: cpuSettings(steps: 300, seed: 10)).train())
        #expect(a == b)
        #expect(a != c)
    }

    @Test func containerRoundTripsExactly() throws {
        let back = try NTEXFormat.decode(Trained.file)
        #expect(NTEXFormat.encode(back) == Trained.file)
        #expect(back.layout == Trained.model.layout && back.name == "Synthetic")
        for (x, y) in [(0, 0), (17, 40), (63, 63)] {
            #expect(back.decodeTexel(mip: 0, x: x, y: y) == Trained.model.decodeTexel(mip: 0, x: x, y: y))
        }
    }

    @Test func batchedDecodeMatchesScalarDecode() {
        let mip = Trained.model.decodeMip(1), extent = Trained.model.size >> 1, o = Trained.model.outputs
        for (x, y) in [(0, 0), (5, 9), (31, 31)] {
            let scalar = Trained.model.decodeTexel(mip: 1, x: x, y: y)
            for k in 0..<o { #expect(abs(mip[(y * extent + x) * o + k] - scalar[k]) < 1e-4) }
        }
    }

    @Test func rejectsMalformedContainers() {
        var corrupt = Trained.file
        corrupt[corrupt.count / 2] ^= 0x55
        #expect(throws: NTEXFormat.ReadError.checksum) { try NTEXFormat.decode(corrupt) }
        #expect(throws: NTEXFormat.ReadError.notNTEX) { try NTEXFormat.decode(Data("nope".utf8)) }
        var wrongMagic = Trained.file; wrongMagic[0] = 0x58
        #expect(throws: NTEXFormat.ReadError.notNTEX) { try NTEXFormat.decode(wrongMagic) }
        #expect(throws: (any Error).self) { try NTEXFormat.decode(Trained.file.prefix(200)) }
    }

    @Test func rejectsInvalidTargets() {
        let bad = MaterialTarget(name: "x", size: 24, layout: ChannelLayout(roles: [.height]), texels: [Float](repeating: 0, count: 24 * 24))
        #expect(throws: TrainingError.self) { try NeuralTextureTrainer(target: bad, settings: cpuSettings()) }
        let nan = MaterialTarget(name: "x", size: 16, layout: ChannelLayout(roles: [.height]), texels: [Float](repeating: .nan, count: 256))
        #expect(throws: TrainingError.self) { try NeuralTextureTrainer(target: nan, settings: cpuSettings()) }
    }
}

@Suite struct ReferenceDecoderTests {
    @Test func cHeaderMatchesSwiftDecoder() {
        let model = Trained.model, o = model.outputs
        Trained.file.withUnsafeBytes { raw in
            // Copy into a 4-byte aligned buffer, as the header requires.
            let aligned = UnsafeMutableRawPointer.allocate(byteCount: raw.count, alignment: 16)
            defer { aligned.deallocate() }
            aligned.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            var out = [Float](repeating: 0, count: 64)
            for (mip, x, y) in [(0, 0, 0), (0, 33, 12), (1, 7, 30), (2, 15, 0)] {
                #expect(ntex_test_decode_texel(aligned, raw.count, UInt32(mip), UInt32(x), UInt32(y), &out) == 0)
                let swift = model.decodeTexel(mip: mip, x: x, y: y)
                for k in 0..<o { #expect(abs(out[k] - swift[k]) < 2e-5, "mip \(mip) (\(x), \(y)) output \(k)") }
            }
            // Trilinear sampling at a texel centre of mip 1, halfway to mip 1, blends the two decodes.
            let u: Float = 0.5 / 32 + 3.0 / 32, v: Float = 0.5 / 32 + 20.0 / 32
            #expect(ntex_test_sample(aligned, raw.count, u, v, 1, &out) == 0)
            let mip1 = model.decodeTexel(mip: 1, x: 3, y: 20)
            for k in 0..<o { #expect(abs(out[k] - mip1[k]) < 2e-5) }
        }
    }

    @Test func gpuParamsMatchTheCParser() throws {
        let words = GPUDecoder.params(for: Trained.model)
        var c = [UInt32](repeating: 0, count: words.count)
        Trained.file.withUnsafeBytes { raw in
            let aligned = UnsafeMutableRawPointer.allocate(byteCount: raw.count, alignment: 16)
            defer { aligned.deallocate() }
            aligned.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            _ = c.withUnsafeMutableBytes { ntex_test_gpu_params(aligned, raw.count, $0.baseAddress!, $0.count) }
        }
        #expect(c == words)
    }

    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil && ProcessInfo.processInfo.environment["NTEX_SKIP_GPU"] == nil))
    func metalShaderMatchesSwiftDecoder() throws {
        try checkGPUDecoder(.perThread)
        try checkGPUDecoder(.simdGroup)
    }

    func checkGPUDecoder(_ kernel: GPUDecoder.Kernel) throws {
        let gpu = try GPUDecoder(preferring: kernel)
        #expect(gpu.kernel == kernel, "the \(kernel) decoder did not compile")
        let decoded = try gpu.decodeAll(Trained.model)
        #expect(decoded.count == Trained.model.mips)
        for mip in 0..<Trained.model.mips {
            let cpu = Trained.model.decodeMip(mip)
            var worst: Float = 0
            for (a, b) in zip(decoded[mip], cpu) { worst = max(worst, abs(a - b)) }
            #expect(worst < 1e-3, "\(kernel) mip \(mip) worst \(worst)")
        }
    }

    @Test func exportsDecoderFiles() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "ntex-dec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let files = try ReferenceDecoder.export(to: folder)
        #expect(files.count == ReferenceDecoder.files.count)
        #expect(try String(contentsOf: folder.appending(path: "ntex_decode_simd.metal"), encoding: .utf8).contains("ntex_decode_mip_simd"))
        #expect(try String(contentsOf: folder.appending(path: "ntex_decode.metal"), encoding: .utf8).contains("kernel void ntex_decode_mip"))
    }
}

@Suite struct BaselineTests {
    @Test func blockCompressionBaselinesAreMeasured() throws {
        let target = Trained.target
        let bc = try BlockCompressionBaseline.measure(target, codec: .bc)
        let astc = try BlockCompressionBaseline.measure(target, codec: .astc4x4)
        let n = target.size, texels = (0..<NeuralTextureModel.mipCount(forSize: n)).reduce(0) { $0 + (n >> $1) * (n >> $1) }
        // BC7 albedo + BC5 normal + BC7 (roughness, AO, height) + BC4 metallic.
        #expect(bc.bytes == texels * 3 + texels / 2)
        #expect(astc.bytes == texels * 4)
        #expect(bc.report.meanPSNR() > 30 && astc.report.meanPSNR() > 30)
        #expect(bc.report.error(.normal)!.angleDegrees! < 3)
    }
}

@Suite(.serialized) struct GPUTrainingTests {
    @Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil && ProcessInfo.processInfo.environment["NTEX_SKIP_GPU"] == nil))
    func gpuBackendTrains() throws {
        var settings = cpuSettings(steps: 400)
        settings.backend = .gpu
        let trainer = try NeuralTextureTrainer(target: Trained.target, settings: settings)
        var losses: [Double] = []
        let model = try trainer.train(reportEvery: 50) { losses.append($0.loss); return .proceed }
        #expect(trainer.backendKind == .gpu)
        #expect(losses.last! < losses.first! * 0.2)
        #expect(QualityReport.measure(model: model, against: Trained.target).meanPSNR() > 30)
    }

    @Test func gpuAndCPUGradientsAgree() throws {
        guard MTLCreateSystemDefaultDevice() != nil, ProcessInfo.processInfo.environment["NTEX_SKIP_GPU"] == nil else { return }
        let shape = NetworkShape(features: 25, hidden: 32, outputs: 7)
        let batch = 64
        let cpu = AccelerateMLP(shape: shape, batch: batch), gpu = try GraphMLP(shape: shape, batch: batch)
        var rng = SplitMix64(seed: 5)
        let params = (0..<shape.parameterCount).map { _ in (rng.uniform() - 0.5) * 0.4 }
        for i in 0..<batch * 25 { let v = rng.uniform(); cpu.features[i] = v; gpu.features[i] = v }
        for i in 0..<batch * 7 { let v = rng.uniform(); cpu.targets[i] = v; gpu.targets[i] = v }
        let weights: [Float] = [1, 1, 1, 0.5, 0.5, 0.5, 2]
        var gc = [Float](repeating: 0, count: shape.parameterCount), gg = gc
        let lc = try cpu.run(parameters: params, outputWeights: weights, parameterGradient: &gc)
        let lg = try gpu.run(parameters: params, outputWeights: weights, parameterGradient: &gg)
        #expect(abs(lc - lg) / lc < 1e-4)
        for i in 0..<gc.count { #expect(abs(gc[i] - gg[i]) < 1e-4 + 1e-3 * abs(gc[i]), "parameter \(i)") }
        for i in 0..<batch * 25 { #expect(abs(cpu.featureGradient[i] - gpu.featureGradient[i]) < 1e-5 + 1e-3 * abs(cpu.featureGradient[i])) }
    }
}
