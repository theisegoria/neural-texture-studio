import Foundation
@testable import NeuralTextureKit
import Testing

@Suite(.serialized) struct SizeTargetTests {
    @Test func payloadBytesAreExact() throws {
        let target = syntheticMaterial(size: 32)
        for density in LatentDensity.allCases {
            for h in SizeTarget.hiddenWidths {
                var s = cpuSettings(steps: 2)
                s.density = density; s.hiddenWidth = h; s.batch = 256
                let model = try NeuralTextureTrainer(target: target, settings: s).train()
                #expect(SizeTarget.payloadBytes(size: target.size, layout: target.layout, density: density, hiddenWidth: h) == model.payloadBytes)
            }
        }
    }

    @Test func selectionFitsAndIsMonotone() {
        let layout = ChannelLayout(roles: ChannelRole.allCases)
        for size in [16, 128, 1024, 4096] {
            let configs = SizeTarget.configurations(size: size, layout: layout)
            #expect(configs.count == LatentDensity.allCases.count * SizeTarget.hiddenWidths.count)
            #expect(zip(configs, configs.dropFirst()).allSatisfy { $0.bytes <= $1.bytes })
            #expect(SizeTarget.best(size: size, layout: layout, budget: configs[0].bytes - 1) == nil)
            #expect(SizeTarget.best(size: size, layout: layout, budget: configs[0].bytes) == configs[0])
            #expect(SizeTarget.best(size: size, layout: layout, budget: Int.max) == configs.last)
            var previous = 0
            for budget in stride(from: configs[0].bytes, through: configs.last!.bytes + 10, by: max(1, configs.last!.bytes / 97)) {
                let best = SizeTarget.best(size: size, layout: layout, budget: budget)!
                #expect(best.bytes <= budget)
                #expect(best.bytes >= previous)
                // Nothing larger that still fits was skipped.
                #expect(!configs.contains { $0.bytes <= budget && $0.bytes > best.bytes })
                previous = best.bytes
            }
        }
    }

    @Test func parsesByteCounts() {
        #expect(SizeTarget.parseBytes("524288") == 524_288)
        #expect(SizeTarget.parseBytes("512K") == 524_288)
        #expect(SizeTarget.parseBytes("2M") == 2_097_152)
        #expect(SizeTarget.parseBytes("1.5mb") == 1_572_864)
        #expect(SizeTarget.parseBytes("300KiB") == 307_200)
        #expect(SizeTarget.parseBytes("1G") == 1_073_741_824)
        #expect(SizeTarget.parseBytes("abc") == nil)
        #expect(SizeTarget.parseBytes("-1M") == nil)
    }

    @Test func qualitySearchStopsAtFirstConfigurationMeetingTheBound() throws {
        let target = syntheticMaterial(size: 32)
        let easy = try SizeTarget.search(target: target, minimumPSNR: 0, base: cpuSettings(), steps: 3)
        #expect(easy.metTarget && easy.trials.count == 1)
        #expect(easy.chosen?.configuration == SizeTarget.configurations(size: 32, layout: target.layout).first)
        let impossible = try SizeTarget.search(target: target, minimumPSNR: 500, budget: SizeTarget.configurations(size: 32, layout: target.layout)[1].bytes,
                                               base: cpuSettings(), steps: 3)
        #expect(!impossible.metTarget && impossible.trials.count == 2 && impossible.chosen != nil)
    }
}

@Suite struct BatchReportTests {
    func record(_ name: String, modelBytes: Int, psnr: Double, bcBytes: Int, astcPSNR: Double) -> MaterialRecord {
        MaterialRecord(name: name, size: 128, roles: [.albedo, .normal], density: "quality", hiddenWidth: 32, modelBytes: modelBytes,
                       bitsPerTexel: Double(modelBytes * 8) / 16384, meanPSNR: psnr,
                       quality: [.init(role: .albedo, psnr: [psnr, psnr + 1], angleDegrees: nil),
                                 .init(role: .normal, psnr: [psnr - 1, psnr], angleDegrees: [1.5, 1.2])],
                       normalAngleDegrees: 1.5,
                       baselines: [.init(codec: .bc, bytes: bcBytes, meanPSNR: 40), .init(codec: .astc4x4, bytes: bcBytes * 2, meanPSNR: astcPSNR)],
                       trainingSeconds: 12.5, backend: "CPU · Accelerate", steps: 600)
    }

    @Test func verdictNeedsSavingsAndQuality() {
        #expect(record("a", modelBytes: 1000, psnr: 40, bcBytes: 1500, astcPSNR: 42).verdict.verdict == .neural)
        #expect(record("b", modelBytes: 1000, psnr: 45, bcBytes: 1499, astcPSNR: 42).verdict.verdict == .blockCompression)
        #expect(record("c", modelBytes: 1000, psnr: 39.9, bcBytes: 3000, astcPSNR: 42).verdict.verdict == .blockCompression)
        #expect(record("c", modelBytes: 1000, psnr: 39.9, bcBytes: 3000, astcPSNR: 42).verdict.reason.contains("below ASTC"))
        #expect(record("d", modelBytes: 1000, psnr: 30, bcBytes: 1000, astcPSNR: 42).verdict.reason.contains("only"))
        var none = record("e", modelBytes: 1000, psnr: 40, bcBytes: 3000, astcPSNR: 40)
        none.baselines = []
        #expect(none.verdict.verdict == .undetermined)
    }

    @Test func csvAndHTMLContainEveryMaterialEscaped() {
        let records = [record("Plain", modelBytes: 1000, psnr: 40, bcBytes: 2000, astcPSNR: 41),
                       record("Rust, \"old\" <panel> & co", modelBytes: 1200, psnr: 35, bcBytes: 1300, astcPSNR: 41)]
        let csv = BatchReport.csv(records)
        let lines = csv.split(separator: "\r\n")
        #expect(lines.count == 3)
        #expect(lines[1].hasPrefix("Plain,"))
        #expect(lines[2].hasPrefix("\"Rust, \"\"old\"\" <panel> & co\","))
        #expect(lines[0].contains("psnr_normal_mip1"))

        let html = BatchReport.html(records)
        #expect(html.contains("Plain"))
        #expect(html.contains("Rust, &quot;old&quot; &lt;panel&gt; &amp; co"))
        #expect(!html.contains("<panel>"))
        #expect(html.contains("prefers-color-scheme: dark"))
        #expect(html.contains("<script>") && html.contains("aria-sort"))
        #expect(html.components(separatedBy: "<details>").count == 3)
    }

    @Test func receiptsMigrate() throws {
        let report = QualityReport(mips: [[.albedo: ChannelError(psnr: 41, meanAbsolute: 0.01, maxAbsolute: 0.1, angleDegrees: nil)]], roles: [.albedo])
        let legacy = """
        {"material":"M","size":64,"density":"quality","steps":10,"batch":8,"backend":"CPU","seconds":1.5,"modelBytes":900,
         "bitsPerTexel":1.7,"meanPSNR":41,"report":\(String(decoding: try JSONEncoder().encode(report), as: UTF8.self)),
         "baselines":[{"codec":"BC7 / BC5 / BC4","bytes":2048,"meanPSNR":40,"report":\(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))},
                      {"codec":"ASTC 4x4","bytes":4096,"meanPSNR":42,"report":\(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))}]}
        """
        let receipt = try JSONDecoder().decode(TrainingReceipt.self, from: Data(legacy.utf8))
        let r = MaterialRecord(receipt: receipt)
        #expect(r.name == "M" && r.roles == [.albedo] && r.hiddenWidth == nil)
        #expect(r.baseline(.bc)?.bytes == 2048 && r.baseline(.astc4x4)?.bytes == 4096)
        #expect(r.psnr(.albedo, mip: 0) == 41)
        #expect(r.verdict.verdict == .neural)
    }
}
