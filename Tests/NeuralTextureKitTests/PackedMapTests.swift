import Foundation
@testable import NeuralTextureKit
import Testing

/// A fresh temporary folder per test.
private func scratchFolder() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appending(path: "PackedMapTests-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

/// A 16 x 16 RGBA image whose components follow distinct 8-bit ramps: value(k, i) = levels[(i * 7 + k * 53) % 256].
private func rampImage(size n: Int = 16, opaque: Bool = false, bitDepth: Int = 8) -> TextureImage {
    let levels = Float(bitDepth == 16 ? 65535 : 255)
    var rgba = [Float](repeating: 0, count: n * n * 4)
    for i in 0..<n * n {
        for k in 0..<4 {
            let code = bitDepth == 16 ? (i * 257 + k * 13_001) % 65536 : (i * 7 + k * 53) % 256
            rgba[i * 4 + k] = Float(code) / levels
        }
        if opaque { rgba[i * 4 + 3] = 1 }
    }
    return TextureImage(width: n, height: n, rgba: rgba, sourceBitDepth: bitDepth)
}

@Suite struct PackedMapDetectionTests {
    @Test(arguments: [
        ("Rock_ORM.png", "ORM"), ("rock_orm_4k.png", "ORM"), ("Rock_OcclusionRoughnessMetallic.png", "ORM"),
        ("Rock_ARM.png", "ARM"), ("rock_rma.tga", "RMA"), ("Rock_MRA.png", "MRA"),
        ("Rock_MetallicSmoothness.png", "Metallic Smoothness"), ("rock_metallicsmoothness.png", "Metallic Smoothness"),
        ("Rock_MaskMap.png", "Mask Map"), ("rock_maskmap_2048.png", "Mask Map"), ("Rock_Smoothness.png", "Smoothness"),
    ] as [(String, String)])
    func detectsPackedNames(name: String, layout: String) {
        #expect(ChannelDetection.packedLayout(forFileName: name)?.name == layout, "\(name)")
    }

    @Test(arguments: ["Rock_BaseColor.png", "Rock_Roughness.png", "Arm_Normal.png", "Rock_Metallic.png", "Rock_AO.png", "Normal_Mask.png"])
    func ordinaryNamesAreNotPacked(name: String) {
        #expect(ChannelDetection.packedLayout(forFileName: name) == nil, "\(name)")
    }

    @Test(arguments: [
        ("Leaf_Opacity.png", ChannelRole.opacity), ("leaf_alpha.png", .opacity), ("Leaf_Transparency.png", .opacity),
        ("leaf_mask.png", .opacity), ("Rock_Cavity.png", .cavity), ("Rock_Metallic.png", .metallic),
    ] as [(String, ChannelRole?)])
    func detectsOpacity(name: String, role: ChannelRole?) {
        #expect(ChannelDetection.role(forFileName: name) == role, "\(name)")
    }

    @Test func layoutComponents() {
        let orm = ChannelDetection.packedLayout(forFileName: "x_ORM.png")!.components
        #expect(orm.map(\.role) == [.ambientOcclusion, .roughness, .metallic, nil])
        let mask = ChannelDetection.packedLayout(forFileName: "x_MaskMap.png")!.components
        #expect(mask.map(\.role) == [.metallic, .ambientOcclusion, nil, .roughness])
        #expect(mask[3].invert && !mask[0].invert)
    }

    @Test func opacityCodeIsAppended() {
        #expect(ChannelRole.opacity.code == 9)
        #expect(ChannelRole.cavity.code == 8 && ChannelRole.albedo.code == 0)
        #expect(ChannelRole.opacity.components == 1 && ChannelRole.opacity.encoding == .linear)
    }

    @Test func singleMapsWinOverPackedComponentsAndAlphaFallsBack() {
        let folder = URL(filePath: "/tmp/x")
        let files = ["Rock_BaseColor.png", "Rock_ORM.png", "Rock_Roughness.png"].map { folder.appending(path: $0) }
        let sources = ChannelDetection.assignRoles(files: files, hasAlpha: { $0.lastPathComponent.contains("BaseColor") }, varyingAlpha: { _ in true })
        #expect(sources[0].role == .albedo && sources[0].components?[3].role == .opacity)
        #expect(sources[1].role == nil && sources[1].components?.map(\.role) == [.ambientOcclusion, nil, .metallic, nil])
        #expect(sources[2].role == .roughness)
        #expect(ChannelSource.problem(in: sources) == nil)

        // A separate opacity map keeps the base colour's alpha unassigned; constant alpha is ignored.
        let withMap = ChannelDetection.assignRoles(files: files + [folder.appending(path: "Rock_Opacity.png")],
                                                   hasAlpha: { _ in true }, varyingAlpha: { _ in true })
        #expect(withMap.first { $0.role == .albedo }?.components == nil)
        let constant = ChannelDetection.assignRoles(files: files, hasAlpha: { _ in true }, varyingAlpha: { _ in false })
        #expect(constant[0].components == nil)
    }

    @Test func scanReadsRealFiles() throws {
        let folder = try scratchFolder(); defer { try? FileManager.default.removeItem(at: folder) }
        try rampImage().writePNG(to: folder.appending(path: "Leaf_BaseColor.png"))
        try rampImage(opaque: true).writePNG(to: folder.appending(path: "Leaf_ORM.png"), channels: 3)
        let sources = try ChannelDetection.scan(folder: folder)
        let base = try #require(sources.first { $0.role == .albedo })
        #expect(base.hasAlpha && base.components?[3].role == .opacity)
        let orm = try #require(sources.first { $0.packedLayoutName == "ORM" })
        #expect(orm.roles == [.ambientOcclusion, .roughness, .metallic])
    }
}

@Suite struct PackedMapImportTests {
    @Test func ormExtractionIsExact() throws {
        let folder = try scratchFolder(); defer { try? FileManager.default.removeItem(at: folder) }
        let image = rampImage(opaque: true)
        let url = folder.appending(path: "Rock_ORM.png")
        try image.writePNG(to: url, channels: 3)
        let source = ChannelSource(url: url, role: nil, components: PackedLayout.known.first { $0.name == "ORM" }!.components)
        let target = try MaterialImporter.makeTarget(name: "orm", sources: [source])
        #expect(target.size == 16 && target.layout.roles == [.roughness, .ambientOcclusion, .metallic])
        for (role, k) in [(ChannelRole.ambientOcclusion, 0), (.roughness, 1), (.metallic, 2)] {
            let e = try #require(target.layout.entry(for: role))
            for i in 0..<256 { #expect(target.texels[i * target.outputs + e.firstOutput] == image.rgba[i * 4 + k], "\(role) \(i)") }
        }
    }

    @Test func smoothnessIsInvertedToRoughness() throws {
        let folder = try scratchFolder(); defer { try? FileManager.default.removeItem(at: folder) }
        var image = rampImage()
        for i in 0..<256 { image.rgba[i * 4 + 3] = max(image.rgba[i * 4 + 3], 1 / 255) } // keep R under non-zero alpha too
        let url = folder.appending(path: "Rock_MetallicSmoothness.png")
        try image.writePNG(to: url)
        let sources = try ChannelDetection.scan(folder: folder)
        #expect(sources[0].packedLayoutName == "Metallic Smoothness")
        let target = try MaterialImporter.makeTarget(name: "ms", sources: sources)
        let r = try #require(target.layout.entry(for: .roughness)), m = try #require(target.layout.entry(for: .metallic))
        for i in 0..<256 {
            #expect(abs(target.texels[i * target.outputs + r.firstOutput] - (1 - image.rgba[i * 4 + 3])) < 1e-6)
            #expect(target.texels[i * target.outputs + m.firstOutput] == image.rgba[i * 4])
        }
    }

    @Test(arguments: [8, 16])
    func baseColourAlphaBecomesOpacityStraight(bitDepth: Int) throws {
        let folder = try scratchFolder(); defer { try? FileManager.default.removeItem(at: folder) }
        var image = rampImage(bitDepth: bitDepth)
        image.rgba[3] = 0; image.rgba[7] = 0
        #expect(image.rgba.enumerated().contains { $0.offset % 4 == 3 && $0.element == 0 }) // colour under zero alpha
        let url = folder.appending(path: "Leaf_BaseColor.png")
        try image.writePNG(to: url, bitDepth: bitDepth)
        // The loader returns straight (un-premultiplied) values exactly, even where alpha is 0.
        let loaded = try TextureImage.load(url)
        #expect(loaded.rgba == image.rgba)
        let sources = try ChannelDetection.scan(folder: folder)
        #expect(sources[0].components?[3].role == .opacity)
        let target = try MaterialImporter.makeTarget(name: "leaf", sources: sources)
        let a = try #require(target.layout.entry(for: .opacity)), c = try #require(target.layout.entry(for: .albedo))
        for i in 0..<256 {
            #expect(target.texels[i * target.outputs + a.firstOutput] == image.rgba[i * 4 + 3])
            for k in 0..<3 { #expect(target.texels[i * target.outputs + c.firstOutput + k] == image.rgba[i * 4 + k]) }
        }
    }

    @Test func roleClaimedTwiceIsRejected() throws {
        let a = URL(filePath: "/tmp/a_ORM.png"), b = URL(filePath: "/tmp/b_AO.png")
        let orm = ChannelSource(url: a, role: nil, components: PackedLayout.known.first { $0.name == "ORM" }!.components)
        let ao = ChannelSource(url: b, role: .ambientOcclusion)
        #expect(ChannelSource.problem(in: [orm, ao]) == .duplicateRole(.ambientOcclusion))
        #expect(throws: MaterialImportError.duplicateRole(.ambientOcclusion)) { try MaterialImporter.makeTarget(name: "x", sources: [orm, ao]) }
        // Vector roles cannot come from a single component; components the whole role reads cannot be reused.
        let vector = ChannelSource(url: a, role: nil, components: [ComponentAssignment(.normal)])
        #expect(ChannelSource.problem(in: [vector]) == .vectorComponent(.normal))
        let overlap = ChannelSource(url: a, role: .albedo, components: [.unused, ComponentAssignment(.roughness)])
        #expect(ChannelSource.problem(in: [overlap]) == .overlappingComponent("a_ORM.png", 1))

        // Assigning through the helper moves the role instead of duplicating it.
        var sources = [orm, ao]
        ChannelSource.assign(.ambientOcclusion, to: b, in: &sources)
        #expect(sources[0].components?[0].role == nil && sources[1].role == .ambientOcclusion)
        ChannelSource.assign(.ambientOcclusion, to: a, component: 0, in: &sources)
        #expect(sources[0].components?[0].role == .ambientOcclusion && sources[1].role == nil)
        ChannelSource.assign(.albedo, to: a, in: &sources)
        #expect(sources[0].role == .albedo && sources[0].components?.prefix(3).allSatisfy { $0.role == nil } == true)
        #expect(ChannelSource.problem(in: sources) == nil)
    }

    @Test func legacySourceJSONDecodes() throws {
        let json = #"{"url":"file:///tmp/a.png","role":"roughness","flipGreen":false}"#
        let s = try JSONDecoder().decode(ChannelSource.self, from: Data(json.utf8))
        #expect(s.role == .roughness && s.components == nil && !s.hasAlpha)
    }
}

@Suite struct OpacityFormatTests {
    private func model(roles: [ChannelRole]) -> NeuralTextureModel {
        let size = 16, hidden = 8, layout = ChannelLayout(roles: roles)
        var rng = SystemRandomNumberGenerator()
        func layer(_ i: Int, _ o: Int) -> NeuralTextureModel.Layer {
            .init(inputs: i, outputs: o, weights: (0..<i * o).map { _ in Float16(Float.random(in: -1...1, using: &rng)) },
                  biases: (0..<o).map { _ in Float.random(in: -1...1, using: &rng) })
        }
        let grids = (0..<NeuralTextureModel.mipCount(forSize: size)).map { m in
            [2, 4].map { d -> NeuralTextureModel.LatentGrid in
                let cells = NeuralTextureModel.cells(size: size, mip: m, divisor: d)
                return .init(cells: cells, scale: Array(repeating: 0.5, count: 8), offset: Array(repeating: -0.25, count: 8),
                             codes: (0..<cells * cells * 8).map { _ in UInt8.random(in: 0...255, using: &rng) })
            }
        }
        return NeuralTextureModel(name: "fmt", size: size, layout: layout, aDivisor: 2, bDivisor: 4, hiddenWidth: hidden, grids: grids,
                                  layers: [layer(NeuralTextureModel.featureCount, hidden), layer(hidden, hidden), layer(hidden, layout.outputs)])
    }

    private func same(_ a: NeuralTextureModel, _ b: NeuralTextureModel) -> Bool {
        a.name == b.name && a.size == b.size && a.layout == b.layout && a.aDivisor == b.aDivisor && a.bDivisor == b.bDivisor
            && a.hiddenWidth == b.hiddenWidth && a.grids == b.grids && a.layers == b.layers
    }

    @Test func minorVersionFollowsOpacity() throws {
        let plain = model(roles: [.albedo, .roughness])
        let plainData = NTEXFormat.encode(plain)
        #expect(try NTEXFormat.minorVersion(of: plainData) == 0)
        #expect(same(try NTEXFormat.decode(plainData), plain))

        let withOpacity = model(roles: [.albedo, .opacity, .normal])
        let data = NTEXFormat.encode(withOpacity)
        #expect(try NTEXFormat.minorVersion(of: data) == 1)
        let decoded = try NTEXFormat.decode(data)
        #expect(same(decoded, withOpacity))
        #expect(decoded.layout.entry(for: .opacity)?.firstOutput == 6)
    }

    @Test func trainsWithOpacity() throws {
        let n = 16
        var maps: [ChannelRole: TextureImage] = [:]
        let ramp = rampImage(size: n)
        maps[.albedo] = ramp
        maps[.opacity] = ramp.component(3)
        let target = MaterialImporter.makeTarget(name: "t", size: n, maps: maps)
        var settings = TrainingSettings()
        settings.backend = .cpu; settings.batch = 256; settings.steps = 50; settings.seed = 1; settings.density = .quality
        let trained = try NeuralTextureTrainer(target: target, settings: settings).train()
        #expect(try NTEXFormat.minorVersion(of: NTEXFormat.encode(trained)) == 1)
    }

    @Test func baselineTreatsOpacityAsScalar() throws {
        let n = 16
        let ramp = rampImage(size: n)
        let target = MaterialImporter.makeTarget(name: "b", size: n, maps: [.albedo: ramp, .opacity: ramp.component(3), .roughness: ramp.component(1)])
        let baseline = try BlockCompressionBaseline.measure(target, codec: .bc)
        #expect(baseline.textures.contains { $0.roles == [.roughness, .opacity] })
    }
}
