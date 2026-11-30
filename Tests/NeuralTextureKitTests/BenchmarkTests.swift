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
}
