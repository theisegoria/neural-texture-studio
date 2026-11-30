import Foundation
@testable import NeuralTextureKit
import Testing

/// The CPU backend's parallel passes must reproduce the serial arithmetic exactly.
@Suite struct DeterminismTests {
    /// Random cells, including heavy clustering in one partition, bucketed both ways for several chunk counts.
    @Test(arguments: [1, 3, 16, 61])
    func parallelBucketingMatchesSerial(chunks: Int) {
        let records = 8 * 4096 + 5, totalCells = 21_845, partitions = 16
        var rng = SplitMix64(seed: UInt64(chunks))
        let cells = (0..<records).map { r in Int32(r % 7 == 0 ? rng.below(40) : rng.below(totalCells)) }
        var serial = [Int32](repeating: -1, count: records), parallel = [Int32](repeating: -2, count: records)
        var serialBounds: [Int] = [], parallelBounds: [Int] = []
        let histogram = UnsafeMutablePointer<Int>.allocate(capacity: chunks * partitions)
        defer { histogram.deallocate() }
        cells.withUnsafeBufferPointer { c in
            serial.withUnsafeMutableBufferPointer { s in
                NeuralTextureTrainer.bucketRecordsSerial(cells: c.baseAddress!, records: records, totalCells: totalCells,
                                                         partitions: partitions, into: s.baseAddress!, bounds: &serialBounds)
            }
            parallel.withUnsafeMutableBufferPointer { p in
                NeuralTextureTrainer.bucketRecordsParallel(cells: c.baseAddress!, records: records, totalCells: totalCells,
                                                           partitions: partitions, chunks: chunks, histogram: histogram,
                                                           into: p.baseAddress!, bounds: &parallelBounds)
            }
        }
        #expect(serialBounds == parallelBounds)
        #expect(serial == parallel)
    }

    /// A whole run (through the quantization-aware phase) with the parallel bucketing and with the serial
    /// reference gives byte-identical models.
    @Test func parallelTrainingMatchesSerialBucketing() throws {
        let target = syntheticMaterial(size: 32)
        let settings = cpuSettings(steps: 240, seed: 11)
        let parallel = try NeuralTextureTrainer(target: target, settings: settings)
        let serial = try NeuralTextureTrainer(target: target, settings: settings)
        serial.serialBucketing = true
        #expect(NTEXFormat.encode(try parallel.train()) == NTEXFormat.encode(try serial.train()))
    }

    /// The element-wise passes (row-chunked SiLU, chunked SiLU derivative, vectorised column sums) match
    /// their serial forms bit for bit.
    @Test func elementWisePassesMatchSerialForms() {
        let rows = 4096 + 17, width = 32
        var rng = SplitMix64(seed: 5)
        let z = (0..<rows * width).map { _ in 6 * rng.normal() }
        var whole = z; siluInPlace(&whole)
        var chunked = z; siluInPlace(&chunked, rows: rows, width: width)
        #expect(whole == chunked)

        var d = (0..<rows * width).map { _ in rng.normal() }
        var reference = d
        for i in 0..<reference.count { let s = 1 / (1 + exp(-z[i])); reference[i] *= s * (1 + z[i] * (1 - s)) }
        multiplySiluDerivative(&d, z)
        #expect(d == reference)

        var sums = [Float](repeating: 0, count: width)
        for r in 0..<rows { for c in 0..<width { sums[c] += z[r * width + c] } }
        #expect(columnSums(z, rows: rows, columns: width) == sums)
    }

    /// Mip-pair sharing (opt-in prototype): odd mips sample the even mip's grids; materializing them
    /// gives a valid .ntex 1.x model; the GPU backend refuses it; old settings JSON still decodes.
    @Test func mipPairSharingPrototype() throws {
        let target = syntheticMaterial(size: 64)
        var settings = cpuSettings(steps: 120, seed: 2)
        settings.mipPairSharing = true
        let shared = try NeuralTextureTrainer(target: target, settings: settings).train()
        #expect(shared.grids[1][0].cells == shared.grids[0][0].cells && shared.grids[1][0].codes == shared.grids[0][0].codes)
        #expect(!shared.hasPerMipGrids)
        let stored = shared.materializingSharedGrids()
        #expect(stored.hasPerMipGrids && stored.grids[1][0].cells == shared.grids[0][0].cells / 2)
        #expect(try NTEXFormat.decode(NTEXFormat.encode(stored)).hasPerMipGrids)
        let finite = shared.decodeMip(1).allSatisfy { $0.isFinite }
        #expect(finite)

        var gpu = settings; gpu.backend = .gpu
        #expect(throws: TrainingError.self) { _ = try NeuralTextureTrainer(target: target, settings: gpu) }

        let old = try JSONEncoder().encode(TrainingSettings())
        var json = try JSONSerialization.jsonObject(with: old) as! [String: Any]
        json.removeValue(forKey: "mipPairSharing")
        let decoded = try JSONDecoder().decode(TrainingSettings.self, from: JSONSerialization.data(withJSONObject: json))
        #expect(!decoded.sharesMipPairs)
    }
}
