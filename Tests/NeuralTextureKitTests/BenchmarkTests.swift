import Foundation
@testable import NeuralTextureKit
import Testing

/// Opt-in measurements on the CPU backend (never the GPU). Run with
/// `NTEX_SKIP_GPU=1 NTEX_BENCH=1 swift test -c release -Xswiftc -enable-testing --filter BenchmarkTests`.
@Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["NTEX_BENCH"] != nil))
struct BenchmarkTests {
    /// The bundled WornPanels sample at `size`² (roles from file names).
    static func wornPanels(size: Int = 256) throws -> MaterialTarget {
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appending(path: "Sources/NeuralTextureStudio/Resources/WornPanels")
        let sources = try ChannelDetection.scan(folder: folder)
        return try MaterialImporter.makeTarget(name: "WornPanels", sources: sources, sizeLimit: size)
    }

    @Test func cpuTrainingThroughput() throws {
        let target = try Self.wornPanels()
        var settings = TrainingSettings()
        settings.backend = .cpu; settings.batch = 8192; settings.steps = Int(ProcessInfo.processInfo.environment["NTEX_BENCH_STEPS"] ?? "") ?? 400; settings.seed = 1
        let trainer = try NeuralTextureTrainer(target: target, settings: settings)
        var rate = 0.0
        let model = try trainer.train(reportEvery: settings.steps) { rate = $0.samplesPerSecond; return .proceed }
        // FNV-1a of the exported bytes: equal hashes before and after an optimisation prove it bit-exact.
        let hash = NTEXFormat.encode(model).reduce(UInt64(0xCBF2_9CE4_8422_2325)) { ($0 ^ UInt64($1)) &* 0x100_0000_01B3 }
        print("BENCH cpu-throughput texels/s=\(Int(rate)) batch=\(settings.batch) steps=\(settings.steps) cores=\(ProcessInfo.processInfo.activeProcessorCount) model-fnv=\(String(hash, radix: 16))")
    }

    /// Block-latent export quality against the source .ntex model (WornPanels 256², a short schedule).
    @Test func blockLatentExportQuality() throws {
        let target = try Self.wornPanels()
        var settings = TrainingSettings(density: .quality, quality: .preview, size: target.size, backend: .cpu)
        settings.steps = Int(ProcessInfo.processInfo.environment["NTEX_BENCH_STEPS"] ?? "") ?? 1500
        let source = try NeuralTextureTrainer(target: target, settings: settings).train()
        let sourceReport = QualityReport.measure(model: source, against: target)
        func line(_ name: String, _ r: QualityReport, _ bits: Double) -> String {
            let mips = (0..<r.mips.count).map { String(format: "%.2f", r.meanPSNR(mip: $0)) }.joined(separator: " ")
            return "BENCH bc \(name) bits/texel=\(String(format: "%.2f", bits)) psnr-per-mip=[\(mips)]"
        }
        print(line("ntex", sourceReport, source.bitsPerTexel))
        for codec in LatentCodec.allCases {
            var bc = BlockLatentSettings()
            bc.codec = codec
            bc.steps = Int(ProcessInfo.processInfo.environment["NTEX_BENCH_BC_STEPS"] ?? "") ?? 1500
            let start = Date()
            let export = try BlockLatentExporter.export(source, target: target, settings: bc)
            print(line(codec.name, export.report, export.model.bitsPerTexel) + " seconds=\(Int(Date().timeIntervalSince(start)))")
        }
    }

    /// Mip-pair grid sharing (opt-in prototype) against the default, PSNR per mip.
    @Test func mipPairSharingPerMip() throws {
        let target = try Self.wornPanels()
        func line(_ name: String, _ model: NeuralTextureModel, bytes: Int) -> String {
            let r = QualityReport.measure(model: model, against: target)
            let mips = (0..<r.mips.count).map { String(format: "%.2f", r.meanPSNR(mip: $0)) }.joined(separator: " ")
            return "BENCH share \(name) bits/texel=\(String(format: "%.2f", Double(bytes * 8) / Double(target.size * target.size))) psnr-per-mip=[\(mips)]"
        }
        for share in [false, true] {
            var settings = TrainingSettings()
            settings.backend = .cpu; settings.batch = 8192; settings.seed = 1
            settings.steps = Int(ProcessInfo.processInfo.environment["NTEX_BENCH_STEPS"] ?? "") ?? 1500
            settings.mipPairSharing = share ? true : nil
            let model = try NeuralTextureTrainer(target: target, settings: settings).train()
            // A shared model stores only the even mips' grids (in a format that could express it).
            let oddGridBytes = share ? model.grids.enumerated().filter { $0.offset % 2 == 1 }.reduce(0) { $0 + $1.element.reduce(0) { $0 + $1.codes.count + 64 } } : 0
            print(line(share ? "shared" : "default", model, bytes: model.payloadBytes - oddGridBytes))
            if share {
                let stored = model.materializingSharedGrids()
                print(line("shared-materialized-ntex", stored, bytes: stored.payloadBytes))
            }
            // The exact storage path: a BC5 .ntexbc (mip-paired for the shared model, minor 1).
            var bc = BlockLatentSettings()
            bc.steps = Int(ProcessInfo.processInfo.environment["NTEX_BENCH_BC_STEPS"] ?? "") ?? 1500
            let export = try BlockLatentExporter.export(model, target: target, settings: bc)
            let mips = (0..<export.report.mips.count).map { String(format: "%.2f", export.report.meanPSNR(mip: $0)) }.joined(separator: " ")
            print("BENCH share \(share ? "shared" : "default")-ntexbc-bc5 paired=\(export.model.sharesMipPairs) bits/texel=\(String(format: "%.2f", export.model.bitsPerTexel)) psnr-per-mip=[\(mips)]")
        }
    }
}
