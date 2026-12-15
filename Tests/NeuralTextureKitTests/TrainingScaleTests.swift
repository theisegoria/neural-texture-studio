import CReferenceDecoder
import Foundation
import Metal
@testable import NeuralTextureKit
import Testing

/// FNV-1a of an encoded model: equal hashes prove a change left training bit-exact.
func fnv(_ data: Data) -> UInt64 { data.reduce(UInt64(0xCBF2_9CE4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x100_0000_01B3 } }

let gpuTestsEnabled = MTLCreateSystemDefaultDevice() != nil && ProcessInfo.processInfo.environment["NTEX_SKIP_GPU"] == nil

/// A shared-grid model trained on the CPU, reused by the mip-pair tests.
enum SharedTrained {
    static let settings: TrainingSettings = { var s = cpuSettings(steps: 600, seed: 2); s.mipPairSharing = true; return s }()
    static let model = try! NeuralTextureTrainer(target: Trained.target, settings: settings).train()
}

@Suite struct TrainingBitExactnessTests {
    /// The CPU backend's models, as hashes recorded on the code before target paging and in-place latent
    /// initialisation (base 0a4e9d4). Unpaged CPU training must keep producing exactly these bytes.
    @Test func cpuModelsAreUnchangedByThePagingRefactor() throws {
        let target = syntheticMaterial(size: 32)
        let plain = try NeuralTextureTrainer(target: target, settings: cpuSettings(steps: 160, seed: 11)).train()
        var shared = cpuSettings(steps: 160, seed: 11); shared.mipPairSharing = true
        let paired = try NeuralTextureTrainer(target: target, settings: shared).train()
        let hashes = (fnv(NTEXFormat.encode(plain)), fnv(NTEXFormat.encode(paired.materializingSharedGrids())))
        print("HASH plain=\(String(hashes.0, radix: 16)) shared=\(String(hashes.1, radix: 16))")
        #expect(String(hashes.0, radix: 16) == Self.plainHash)
        #expect(String(hashes.1, radix: 16) == Self.sharedHash)
    }
    static let plainHash = "f001e3efa02fafee"
    static let sharedHash = "86529a579db94fec"
}

@Suite struct TargetPagerTests {
    static let target = syntheticMaterial(size: 64)

    @Test func unpagedStoreIsTheMipChain() {
        let pager = TargetPager(size: 64, outputs: Self.target.outputs, tile: nil, seed: 1)
        let store = UnsafeMutablePointer<Float>.allocate(capacity: pager.slotFloats)
        defer { store.deallocate() }
        pager.fillSlot(store, material: Self.target.texels, tile: 0)
        let chain = Self.target.mipChain().flatMap(\.texels)
        #expect(chain.count == pager.slotFloats)
        #expect(Array(UnsafeBufferPointer(start: store, count: pager.slotFloats)) == chain)
    }

    /// Every tile's windows read exactly the mip chain's values, bit for bit, for paged and resident mips.
    @Test(arguments: [16, 32])
    func pagedWindowsReadTheMipChain(tile: Int) {
        let o = Self.target.outputs, chain = Self.target.mipChain()
        let pager = TargetPager(size: 64, outputs: o, tile: tile, seed: 1)
        #expect(pager.isPaged && pager.tilesPerSide == 64 / tile && pager.pagedMips == (tile == 16 ? 2 : 1))
        let store = UnsafeMutablePointer<Float>.allocate(capacity: pager.slotFloats)
        defer { store.deallocate() }
        pager.fillSlot(store, material: Self.target.texels, tile: 0)
        for t in 0..<pager.tileCount {
            pager.fillTile(store, material: Self.target.texels, tile: t)
            for (m, w) in pager.windows(tile: t).enumerated() {
                let extent = 64 >> m
                for y in w.originY..<w.originY + w.side { for x in w.originX..<w.originX + w.side { for k in 0..<o {
                    let stored = store[w.offset + ((y - w.originY) * w.side + (x - w.originX)) * o + k]
                    if stored != chain[m].texels[(y * extent + x) * o + k] { Issue.record("tile \(t) mip \(m) (\(x), \(y))"); return }
                } } }
            }
        }
    }

    @Test(arguments: TrainingSettings.TileSteps.allCases)
    func tileScheduleVisitsEveryTileEachRound(dwell: TrainingSettings.TileSteps) {
        let pager = TargetPager(size: 64, outputs: 1, tile: 16, seed: 9, tileSteps: dwell)
        let previous = TargetPager(size: 64, outputs: 1, tile: 16, seed: 9)
        #expect(previous.phaseSteps == 4 && pager.phaseSteps == dwell.rawValue)
        let phases = pager.tileCount * 3
        let tiles = (0..<phases).map { pager.tile(forStep: $0 * dwell.rawValue) }
        for round in 0..<3 { #expect(Set(tiles[round * 16..<(round + 1) * 16]) == Set(0..<16)) }
        #expect(tiles[0..<16] != tiles[16..<32], "rounds should be reshuffled")
        for step in 0..<(phases * dwell.rawValue) {
            let phase = step / dwell.rawValue
            #expect(pager.tile(forStep: step) == previous.tile(forStep: phase * 4))
        }
    }

    @Test func legacySettingsKeepTheExistingSchedule() throws {
        let encoded = try JSONEncoder().encode(TrainingSettings())
        let legacy = try JSONDecoder().decode(TrainingSettings.self, from: encoded)
        #expect(legacy.tileSteps == nil && legacy.stepsPerTile == .four)
        for dwell in TrainingSettings.TileSteps.allCases {
            var settings = legacy
            settings.tileSteps = dwell
            let roundTrip = try JSONDecoder().decode(TrainingSettings.self, from: JSONEncoder().encode(settings))
            #expect(roundTrip.tileSteps == dwell)
        }
        for value in [-1, 0, 3, 5, 16] {
            #expect(TrainingSettings.TileSteps(rawValue: value) == nil)
        }
    }

    @Test func dwellIsIgnoredWhenUnpagedAndFourRetainsTheDefaultBytes() throws {
        func bytes(tile: Int, dwell: TrainingSettings.TileSteps?) throws -> Data {
            var settings = cpuSettings(steps: 18)
            settings.batch = 1024
            settings.tiling = tile
            settings.tileSteps = dwell
            let model = try NeuralTextureTrainer(target: Self.target, settings: settings).train()
            return NTEXFormat.encode(model)
        }
        let plain = try bytes(tile: 0, dwell: nil)
        let paged = try bytes(tile: 16, dwell: nil)
        #expect(try bytes(tile: 0, dwell: .one) == plain)
        #expect(try bytes(tile: 16, dwell: .four) == paged)
        let fast = try bytes(tile: 16, dwell: .one)
        #expect(fast != paged)
        #expect(try bytes(tile: 16, dwell: .one) == fast)
    }

    @Test func tileSizeRules() {
        #expect(TargetPager.tileSize(size: 2048, requested: nil) == nil)
        #expect(TargetPager.tileSize(size: 4096, requested: nil) == 1024)
        #expect(TargetPager.tileSize(size: 8192, requested: nil) == 1024)
        #expect(TargetPager.tileSize(size: 4096, requested: 0) == nil)
        #expect(TargetPager.tileSize(size: 4096, requested: 700) == 512)
        #expect(TargetPager.tileSize(size: 4096, requested: 64) == 256, "at most 16 tiles per side")
        #expect(TargetPager.tileSize(size: 64, requested: 64) == nil)
    }

    /// The CPU path with paging: every drawn sample of a paged mip lies inside the current tile, and its
    /// target is the mip chain's value at that texel.
    @Test(arguments: TrainingSettings.TileSteps.allCases)
    func pagedCPUGatherReadsTheMipChain(dwell: TrainingSettings.TileSteps) throws {
        var settings = cpuSettings(steps: 3 * dwell.rawValue + 1, seed: 5)
        settings.tileSteps = dwell
        settings.tiling = 16; settings.batch = 1024
        let trainer = try NeuralTextureTrainer(target: Self.target, settings: settings)
        #expect(trainer.targetPager.phaseSteps == dwell.rawValue)
        _ = try trainer.train(reportEvery: 1000)
        let chain = Self.target.mipChain(), o = Self.target.outputs
        let windows = trainer.targetPager.windows(tile: trainer.targetPager.tile(forStep: settings.steps - 1))
        for (s, sample) in trainer.lastSamples.enumerated() {
            let w = windows[sample.mip]
            #expect((w.originX..<w.originX + w.side).contains(sample.x) && (w.originY..<w.originY + w.side).contains(sample.y))
            let extent = 64 >> sample.mip
            let expected = Array(chain[sample.mip].texels[(sample.y * extent + sample.x) * o..<(sample.y * extent + sample.x + 1) * o])
            if trainer.lastSample(s).target != expected { Issue.record("sample \(s)"); break }
        }
    }

    /// Paging changes the order texels are seen in, not what is learnt: a paged run lands near the
    /// unpaged one.
    @Test func pagedTrainingConvergesLikeUnpaged() throws {
        var paged = cpuSettings(steps: 900, seed: 3); paged.tiling = 32
        let p = QualityReport.measure(model: try NeuralTextureTrainer(target: Self.target, settings: paged).train(), against: Self.target).meanPSNR()
        let u = QualityReport.measure(model: try NeuralTextureTrainer(target: Self.target, settings: cpuSettings(steps: 900, seed: 3)).train(),
                                      against: Self.target).meanPSNR()
        print("PAGED psnr paged=\(p) unpaged=\(u)")
        #expect(p > u - 1.5, "paged \(p) dB vs unpaged \(u) dB")
    }
}

@Suite struct TrainingMemoryPlanTests {
    /// Albedo, normal, roughness, AO, height, metallic, emissive, bent normal, cavity: 17 outputs.
    static let nineRoles = ChannelLayout(roles: [.albedo, .normal, .roughness, .ambientOcclusion, .height, .metallic,
                                                 .emissive, .bentNormal, .cavity])

    @Test func fourKNineRolePlanStaysUnderBudget() {
        #expect(Self.nineRoles.outputs == 17)
        for backend in [TrainingBackend.gpu, .cpu] {
            let settings = TrainingSettings(density: .quality, quality: .standard, size: 4096, backend: backend)
            let plan = TrainingMemoryPlan(size: 4096, outputs: 17, settings: settings)
            print("PLAN 4096 \(backend): \(plan.summary)")
            #expect(plan.tileSize == 1024)
            #expect(plan.totalBytes < TrainingMemoryPlan.budget4K, "\(plan.summary)")
            var unpaged = settings; unpaged.tiling = 0
            let full = TrainingMemoryPlan(size: 4096, outputs: 17, settings: unpaged)
            #expect(full.targetBytes > 3 * plan.targetBytes, "paging should cut the target store")
        }
    }

    @Test func eightKNineRolePlanFitsIn24GB() {
        let settings = TrainingSettings(density: .quality, quality: .standard, size: 8192, backend: .gpu)
        let plan = TrainingMemoryPlan(size: 8192, outputs: 17, settings: settings)
        print("PLAN 8192 gpu: \(plan.summary)")
        #expect(plan.totalBytes < TrainingMemoryPlan.budget8K, "\(plan.summary)")
        #expect(plan.fits(physicalMemory: 24 << 30))
    }

    @Test func mipPairSharingCutsLatentsByAFifth() {
        var settings = TrainingSettings(); settings.mipPairSharing = true
        let shared = TrainingMemoryPlan(size: 4096, outputs: 17, settings: settings)
        let plain = TrainingMemoryPlan(size: 4096, outputs: 17, settings: TrainingSettings())
        let ratio = Double(shared.latentCells) / Double(plain.latentCells)
        #expect(ratio > 0.75 && ratio < 0.85, "ratio \(ratio)")
    }

    /// The plan's target store and latent cells are the trainer's.
    @Test func planMatchesTheTrainer() throws {
        for (tiling, share) in [(nil, false), (16, true)] as [(Int?, Bool)] {
            var settings = cpuSettings(steps: 1); settings.tiling = tiling; settings.mipPairSharing = share ? true : nil
            let trainer = try NeuralTextureTrainer(target: TargetPagerTests.target, settings: settings)
            let plan = TrainingMemoryPlan(target: TargetPagerTests.target, settings: settings)
            #expect(plan.targetBytes == trainer.targetPager.slotFloats * 4)
            let cells = Dictionary(trainer.latentGrids.map { ($0.first, $0.cells * $0.cells) }, uniquingKeysWith: { a, _ in a }).values.reduce(0, +)
            #expect(plan.latentCells == cells)
        }
    }
}

@Suite(.serialized) struct GPUMipPairTests {
    /// The GPU gather on a shared-grid table reads the same features as the CPU reference decoder, and
    /// the scatter accumulates the same latent gradient as a serial CPU sum. GPU: run under the lock.
    @Test(.enabled(if: gpuTestsEnabled), arguments: [nil, 16] as [Int?])
    func gpuGatherAndScatterMatchTheCPU(tiling: Int?) throws {
        let model = SharedTrained.model, target = Trained.target
        var settings = SharedTrained.settings; settings.backend = .gpu; settings.batch = 2048; settings.tiling = tiling
        let trainer = try NeuralTextureTrainer(target: target, settings: settings, context: try GPUTrainingContext())
        let pipeline = try #require(trainer.gpuPipeline), table = trainer.latentGrids
        // Load the CPU model's dequantized latents into the GPU's latent buffer, owned grids only.
        let latents = pipeline.latents.contents().assumingMemoryBound(to: Float.self)
        for (gi, g) in table.enumerated() where gi / 2 % 2 == 0 {
            let grid = model.grids[gi / 2][gi % 2]
            for cell in 0..<g.cells * g.cells { for c in 0..<8 { latents[(g.first + cell) * 8 + c] = grid.value(cell: cell, channel: c) } }
        }
        var rng = SplitMix64(seed: 3)
        let F = NeuralTextureModel.featureCount, B = settings.batch
        let dx = (0..<B * F).map { _ in rng.uniform() - 0.5 }
        try pipeline.gatherAndScatterForTesting(step: 0, quantized: false, featureGradient: dx)

        let chain = target.mipChain(), o = target.outputs
        let features = pipeline.network.featureBuffer.contents().assumingMemoryBound(to: Float.self)
        let targets = pipeline.network.targetBuffer.contents().assumingMemoryBound(to: Float.self)
        let mips = pipeline.sampleMips.contents().assumingMemoryBound(to: UInt32.self)
        let texels = pipeline.sampleTexels.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
        var expectedGradient = [Float](repeating: 0, count: (table.map { $0.first + $0.cells * $0.cells }.max() ?? 0) * 8)
        var sawOdd = false
        for s in 0..<B {
            let mip = Int(mips[s]), x = Int(texels[s].x), y = Int(texels[s].y), extent = target.size >> mip
            sawOdd = sawOdd || mip % 2 == 1
            var reference = [Float](repeating: 0, count: F)
            reference.withUnsafeMutableBufferPointer { model.features(mip: mip, x: x, y: y, into: $0.baseAddress!) }
            for k in 0..<F where abs(features[s * F + k] - reference[k]) > 2e-5 {
                Issue.record("sample \(s) mip \(mip) feature \(k): \(features[s * F + k]) vs \(reference[k])"); return
            }
            for k in 0..<o where targets[s * o + k] != chain[mip].texels[(y * extent + x) * o + k] {
                Issue.record("sample \(s) target \(k)"); return
            }
            let u = (Float(x) + 0.5) / Float(extent), v = (Float(y) + 0.5) / Float(extent)
            for kind in 0..<2 {
                let g = table[mip * 2 + kind]
                let fp = Footprint(cells: g.cells, gx: u * Float(g.cells) - 0.5, gy: v * Float(g.cells) - 0.5)
                for j in 0..<4 { for c in 0..<8 { expectedGradient[(g.first + fp.cell(j)) * 8 + c] += fp.weight(j) * dx[s * F + kind * 8 + c] } }
            }
        }
        #expect(sawOdd, "the batch should draw odd mips")
        let gradient = pipeline.latentGradient.contents().assumingMemoryBound(to: Float.self)
        for i in expectedGradient.indices where abs(gradient[i] - expectedGradient[i]) > 1e-4 + 1e-4 * abs(expectedGradient[i]) {
            Issue.record("latent gradient \(i): \(gradient[i]) vs \(expectedGradient[i])"); return
        }
    }

    /// GPU training with shared grids converges, and a second material reuses the context's library,
    /// graph and buffers. GPU: run under the lock.
    @Test(.enabled(if: gpuTestsEnabled))
    func gpuSharedTrainingConvergesAndReusesTheContext() throws {
        let context = try GPUTrainingContext()
        var settings = SharedTrained.settings; settings.backend = .gpu; settings.steps = 600
        var psnrs: [Double] = []
        for _ in 0..<2 {
            let model = try NeuralTextureTrainer(target: Trained.target, settings: settings, context: context).train()
            #expect(model.sharesMipPairs)
            psnrs.append(QualityReport.measure(model: model, against: Trained.target).meanPSNR())
        }
        print("GPU shared psnr \(psnrs) counters \(context.counters)")
        #expect(psnrs.allSatisfy { $0 > 30 })
        #expect(context.counters.networksCreated == 1 && context.counters.networksReused == 1)
        #expect(context.counters.buffersReused >= context.counters.buffersCreated / 2)
    }

    /// Exercise a full round and a reshuffle, including use of each double-buffered slot.
    @Test(.enabled(if: gpuTestsEnabled), arguments: TrainingSettings.TileSteps.allCases)
    func gpuPagingUsesTheSeededWindow(dwell: TrainingSettings.TileSteps) throws {
        let target = TargetPagerTests.target, chain = target.mipChain()
        var settings = cpuSettings(steps: 80, seed: 5)
        settings.backend = .gpu
        settings.batch = 1024
        settings.tiling = 16
        settings.tileSteps = dwell
        let trainer = try NeuralTextureTrainer(target: target, settings: settings)
        let pipeline = try #require(trainer.gpuPipeline)
        let gradient = [Float](repeating: 0, count: settings.batch * NeuralTextureModel.featureCount)
        let pager = TargetPager(size: target.size, outputs: target.outputs, tile: 16, seed: 5, tileSteps: dwell)
        for step in 0..<(18 * dwell.rawValue) {
            try pipeline.gatherAndScatterForTesting(step: step, quantized: false, featureGradient: gradient)
            let windows = pager.windows(tile: pager.tile(forStep: step))
            let mips = pipeline.sampleMips.contents().assumingMemoryBound(to: UInt32.self)
            let texels = pipeline.sampleTexels.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
            let values = pipeline.network.targetBuffer.contents().assumingMemoryBound(to: Float.self)
            var fine = false
            for sample in 0..<settings.batch {
                let mip = Int(mips[sample]), x = Int(texels[sample].x), y = Int(texels[sample].y)
                guard windows.indices.contains(mip) else { Issue.record("Invalid mip at step \(step)"); return }
                let w = windows[mip]
                fine = fine || mip < pager.pagedMips
                guard (w.originX..<(w.originX + w.side)).contains(x), (w.originY..<(w.originY + w.side)).contains(y) else {
                    Issue.record("Wrong GPU tile at step \(step), mip \(mip)"); return
                }
                let start = (y * chain[mip].size + x) * target.outputs
                for k in 0..<target.outputs where values[sample * target.outputs + k] != chain[mip].texels[start + k] {
                    Issue.record("Stale target slot at step \(step), sample \(sample)"); return
                }
            }
            #expect(fine)
        }
    }

    /// A paged GPU run (tiles of 16 on the 64² material) trains. GPU: run under the lock.
    @Test(.enabled(if: gpuTestsEnabled))
    func gpuPagedTrainingConverges() throws {
        var settings = cpuSettings(steps: 800); settings.backend = .gpu; settings.tiling = 16
        let model = try NeuralTextureTrainer(target: Trained.target, settings: settings).train()
        let psnr = QualityReport.measure(model: model, against: Trained.target).meanPSNR()
        print("GPU paged psnr \(psnr)")
        #expect(psnr > 30)
    }
}

@Suite struct MipPairedBlockLatentTests {
    static let export = try! BlockLatentExporter.export(SharedTrained.model, target: Trained.target, settings: BlockExports.settings(.bc5, steps: 600))

    @Test func sharedModelIsDetected() {
        #expect(SharedTrained.model.sharesMipPairs)
        #expect(!Trained.model.sharesMipPairs)
        #expect(!SharedTrained.model.materializingSharedGrids().sharesMipPairs)
    }

    @Test func pairedExportStoresOnlyEvenLevelsAndRoundTrips() throws {
        let model = Self.export.model
        #expect(model.sharesMipPairs)
        #expect(model.levels.allSatisfy { $0.count == (model.mips + 1) / 2 })
        let file = BlockLatentFormat.encode(model)
        #expect(try BlockLatentFormat.decode(file).sharesMipPairs)
        #expect(BlockLatentFormat.encode(try BlockLatentFormat.decode(file)) == file)
        // Header: minor 1 and a mip-paired codec code, which a 1.0 reader rejects (it accepts codes 0 and 1).
        #expect(file[6] == 1 && file[7] == 0)
        let codec = UInt32(file[16]) | UInt32(file[17]) << 8
        #expect(codec == 3)
        // An unpaired export keeps writing 1.0.
        let plain = BlockLatentFormat.encode(BlockExports.bc5.model)
        #expect(plain[6] == 0 && plain[16] == 1)
        // Fewer latent bytes than the export of the same model materialized to per-mip grids.
        #expect(model.payloadBytes < BlockExports.bc5.model.payloadBytes)
        let report = Self.export.report
        print("PAIRED bc5 psnr-per-mip \((0..<report.mips.count).map { report.meanPSNR(mip: $0) }) bits/texel \(model.bitsPerTexel)")
        #expect(report.meanPSNR(mip: 1) > 28)
    }

    @Test func unknownCodecIsRefusedByName() throws {
        var file = BlockLatentFormat.encode(Self.export.model)
        file[16] = 4
        // Re-seal the CRC so only the codec is wrong.
        let crc = CRC32.checksum(file.prefix(file.count - 4))
        withUnsafeBytes(of: crc.littleEndian) { file.replaceSubrange(file.count - 4..<file.count, with: $0) }
        #expect(throws: BlockLatentFormat.ReadError.unsupportedCodec(4)) { try BlockLatentFormat.decode(file) }
    }

    /// The C reference decoder reads the mip-paired file and agrees with the Swift decoder on even and odd mips.
    @Test func cDecoderMatchesSwiftOnPairedFiles() throws {
        let model = Self.export.model, file = BlockLatentFormat.encode(model), o = model.outputs
        file.withUnsafeBytes { raw in
            let aligned = UnsafeMutableRawPointer.allocate(byteCount: raw.count, alignment: 16)
            defer { aligned.deallocate() }
            aligned.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            var out = [Float](repeating: 0, count: 64)
            for mip in 0..<model.mips {
                let extent = model.size >> mip
                for (x, y) in [(0, 0), (extent / 3, extent - 1), (extent - 1, extent / 2)] {
                    #expect(ntexbc_test_decode_texel(aligned, raw.count, UInt32(mip), UInt32(x), UInt32(y), &out) == 0)
                    let reference = model.decodeTexel(mip: mip, x: x, y: y)
                    for k in 0..<o { #expect(abs(out[k] - reference[k]) < 2e-5, "mip \(mip) output \(k)") }
                }
            }
        }
    }

    /// The Metal decoder (exact and sampled paths) on the mip-paired file. GPU: run under the lock.
    @Test(.enabled(if: gpuTestsEnabled))
    func metalDecoderMatchesSwiftOnPairedFiles() throws {
        let device = MTLCreateSystemDefaultDevice()!
        let model = Self.export.model
        guard device.supportsBCTextureCompression else { return }
        let rule = try #require(try BC5Codec.Interpolation.probe(device: device), "unknown BC5 rule on \(device.name)")
        let deviceModel = model.decodingBC5(with: rule)
        let library = try device.makeLibrary(source: try ReferenceDecoder.source("ntexbc_decode.metal"), options: nil)
        let file = BlockLatentFormat.encode(model), textures = try model.makeTextures(device: device)
        let fileBuffer = file.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: file.count)! }
        let params = model.gpuParams()
        #expect(params.count == 2112)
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
                    for k in 0..<model.outputs {
                        #expect(abs(gpu[(y * extent + x) * model.outputs + k] - reference[k]) < tolerance, "\(kernel) mip \(mip)")
                    }
                }
            }
        }
    }
}

/// Explicit, long-running comparison. Run this suite in isolation and choose one backend.
@Suite(.serialized) struct PagingQuality4KTests {
    private struct Result: Encodable {
        let backend: String
        let size: Int, materialSeed: UInt64, seed: UInt64, steps: Int, batch: Int
        let tileSize: Int, stepsPerTile: Int, plannedTargetBytes: Int, plannedTotalBytes: Int
        let trainingSeconds: Double, samplesPerSecond: Double, modelBytes: Int
        let meanMip0DB: Double, meanMip1DB: Double, mip0DBByRole: [String: Double]
        let deltaVsUnpagedDB: Double, deltaVsFourStepsDB: Double?
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["NTEX_PAGING_4K"] != nil))
    func matchedTileCadence() throws {
        let choice = try #require(ProcessInfo.processInfo.environment["NTEX_PAGING_4K"])
        let backend = try #require(TrainingBackend(rawValue: choice))
        try #require(backend == .cpu || backend == .gpu, "Choose cpu or gpu explicitly")
        if backend == .gpu { try #require(gpuTestsEnabled, "GPU checks are disabled or unavailable") }
        let size = 4096, materialSeed: UInt64 = 7
        var base = TrainingSettings(density: .quality, quality: .preview, size: size, backend: backend)
        base.seed = 3
        base.batch = 32_768
        base.steps = 16_640 // 260 complete four-step rounds, identically many samples in every arm.
        base.tiling = 0
        let full = TrainingMemoryPlan(size: size, outputs: 17, settings: base)
        try #require(full.fits(), "Unpaged comparison exceeds the planned memory allowance")
        let target = DemoMaterial.target(size: size, seed: materialSeed)
        try #require(target.outputs == 17 && target.size == size)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var unpaged: Double?, four: Double?
        // A fresh context per arm releases the previous run's target buffers before the next allocation.
        // Time only train(), with the trainer already initialized, matching the CLI's measurement.
        for dwell in [nil, .four, .two, .one] as [TrainingSettings.TileSteps?] {
            try autoreleasepool {
                var settings = base
                settings.tiling = dwell == nil ? 0 : 1024
                settings.tileSteps = dwell
                let plan = TrainingMemoryPlan(target: target, settings: settings)
                let context = backend == .gpu ? try GPUTrainingContext() : nil
                let trainer = try NeuralTextureTrainer(target: target, settings: settings, context: context)
                let start = ProcessInfo.processInfo.systemUptime
                let model = try trainer.train(reportEvery: 25)
                let seconds = ProcessInfo.processInfo.systemUptime - start
                try #require(seconds > 0 && trainer.step == settings.steps)
                let report = QualityReport.measure(model: model, against: target)
                let psnr = report.meanPSNR()
                try #require(psnr.isFinite && report.mips.count >= 2)
                if dwell == nil { unpaged = psnr }
                if dwell == .four { four = psnr }
                // The four-step delta is filled once its baseline has been measured.
                let byRole = Dictionary(uniqueKeysWithValues: report.mips[0].map { ($0.key.rawValue, $0.value.psnr) })
                let result = Result(backend: trainer.backendName, size: size, materialSeed: materialSeed, seed: settings.seed,
                                    steps: settings.steps, batch: settings.batch, tileSize: plan.tileSize ?? 0,
                                    stepsPerTile: dwell?.rawValue ?? 0, plannedTargetBytes: plan.targetBytes,
                                    plannedTotalBytes: plan.totalBytes, trainingSeconds: seconds,
                                    samplesPerSecond: Double(settings.steps * settings.batch) / seconds,
                                    modelBytes: model.payloadBytes, meanMip0DB: psnr, meanMip1DB: report.meanPSNR(mip: 1),
                                    mip0DBByRole: byRole, deltaVsUnpagedDB: psnr - (unpaged ?? psnr),
                                    deltaVsFourStepsDB: four.map { psnr - $0 })
                print("PAGING_4K " + String(decoding: try encoder.encode(result), as: UTF8.self))
            }
        }
    }
}
