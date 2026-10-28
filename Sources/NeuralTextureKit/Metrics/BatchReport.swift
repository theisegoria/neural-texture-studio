import Foundation

/// The JSON receipt `neural-texture train --report` writes. Fields added after the first release are optional,
/// so older receipts still decode.
public struct TrainingReceipt: Codable, Sendable {
    public struct Baseline: Codable, Sendable {
        /// The codec's title (as older receipts wrote it) or its raw value.
        public var codec: String
        public var bytes: Int
        public var meanPSNR: Double
        public var report: QualityReport
        public init(codec: String, bytes: Int, meanPSNR: Double, report: QualityReport) {
            self.codec = codec; self.bytes = bytes; self.meanPSNR = meanPSNR; self.report = report
        }
    }
    public var material: String
    public var size: Int
    public var density: String
    public var steps: Int
    public var batch: Int
    public var backend: String
    public var seconds: Double
    public var modelBytes: Int
    public var bitsPerTexel: Double
    public var meanPSNR: Double
    public var report: QualityReport
    public var baselines: [Baseline]
    public var hiddenWidth: Int?
    public var roleWeights: [String: Float]?

    public init(material: String, size: Int, density: String, steps: Int, batch: Int, backend: String, seconds: Double,
                modelBytes: Int, bitsPerTexel: Double, meanPSNR: Double, report: QualityReport, baselines: [Baseline],
                hiddenWidth: Int? = nil, roleWeights: [String: Float]? = nil) {
        self.material = material; self.size = size; self.density = density; self.steps = steps; self.batch = batch
        self.backend = backend; self.seconds = seconds; self.modelBytes = modelBytes; self.bitsPerTexel = bitsPerTexel
        self.meanPSNR = meanPSNR; self.report = report; self.baselines = baselines
        self.hiddenWidth = hiddenWidth; self.roleWeights = roleWeights
    }
}

/// One material's row in a library report.
public struct MaterialRecord: Codable, Sendable, Hashable {
    public struct RoleQuality: Codable, Sendable, Hashable {
        public var role: ChannelRole
        /// PSNR per mip, in dB.
        public var psnr: [Double]
        /// Mean normal angle error per mip, in degrees (unit-vector roles only).
        public var angleDegrees: [Double]?
    }
    public struct Baseline: Codable, Sendable, Hashable {
        public var codec: BlockCompressionBaseline.Codec
        public var bytes: Int
        /// Mean mip-0 PSNR over the material's channels.
        public var meanPSNR: Double
    }
    public enum Verdict: String, Codable, Sendable { case neural, blockCompression, undetermined
        public var title: String {
            switch self {
            case .neural: "Neural"
            case .blockCompression: "Block compression"
            case .undetermined: "Undetermined"
            }
        }
    }

    public var name: String
    public var size: Int
    public var roles: [ChannelRole]
    public var density: String
    public var hiddenWidth: Int?
    public var modelBytes: Int
    public var bitsPerTexel: Double
    public var meanPSNR: Double
    public var quality: [RoleQuality]
    /// Mip-0 normal (or bent normal) angle error, in degrees.
    public var normalAngleDegrees: Double?
    public var baselines: [Baseline]
    public var trainingSeconds: Double?
    public var backend: String?
    public var steps: Int?

    /// A neural model wins when it is at least this many times smaller than BC…
    public static let requiredSavings = 1.5
    /// …and its mean PSNR is at most this far below ASTC 4×4.
    public static let allowedPSNRDeficit = 2.0

    public init(name: String, size: Int, roles: [ChannelRole], density: String, hiddenWidth: Int?, modelBytes: Int,
                bitsPerTexel: Double, meanPSNR: Double, quality: [RoleQuality], normalAngleDegrees: Double?,
                baselines: [Baseline], trainingSeconds: Double?, backend: String?, steps: Int?) {
        self.name = name; self.size = size; self.roles = roles; self.density = density; self.hiddenWidth = hiddenWidth
        self.modelBytes = modelBytes; self.bitsPerTexel = bitsPerTexel; self.meanPSNR = meanPSNR; self.quality = quality
        self.normalAngleDegrees = normalAngleDegrees; self.baselines = baselines; self.trainingSeconds = trainingSeconds
        self.backend = backend; self.steps = steps
    }

    /// A record for a trained model, its quality report and measured baselines.
    public init(name: String? = nil, model: NeuralTextureModel, report: QualityReport?, baselines: [BlockCompressionBaseline],
                trainingSeconds: Double? = nil, backend: String? = nil, steps: Int? = nil) {
        self.init(name: name ?? model.name, size: model.size, roles: model.layout.roles,
                  density: model.density?.rawValue ?? "\(model.aDivisor)/\(model.bDivisor)", hiddenWidth: model.hiddenWidth,
                  modelBytes: model.payloadBytes, bitsPerTexel: model.bitsPerTexel, meanPSNR: report?.meanPSNR() ?? .nan,
                  quality: report.map(Self.quality) ?? [], normalAngleDegrees: report.flatMap(Self.normalAngle),
                  baselines: baselines.map { Baseline(codec: $0.codec, bytes: $0.bytes, meanPSNR: $0.report.meanPSNR()) },
                  trainingSeconds: trainingSeconds, backend: backend, steps: steps)
    }

    /// Migrates a JSON receipt written by `neural-texture train --report`.
    public init(receipt r: TrainingReceipt) {
        let baselines = r.baselines.compactMap { b -> Baseline? in
            guard let codec = BlockCompressionBaseline.Codec.allCases.first(where: { $0.title == b.codec || $0.rawValue == b.codec }) else { return nil }
            return Baseline(codec: codec, bytes: b.bytes, meanPSNR: b.meanPSNR)
        }
        self.init(name: r.material, size: r.size, roles: r.report.roles, density: r.density, hiddenWidth: r.hiddenWidth,
                  modelBytes: r.modelBytes, bitsPerTexel: r.bitsPerTexel, meanPSNR: r.meanPSNR, quality: Self.quality(r.report),
                  normalAngleDegrees: Self.normalAngle(r.report), baselines: baselines, trainingSeconds: r.seconds,
                  backend: r.backend, steps: r.steps)
    }

    static func quality(_ report: QualityReport) -> [RoleQuality] {
        report.roles.map { role in
            let errors = report.mips.indices.compactMap { report.error(role, mip: $0) }
            let angles = errors.compactMap(\.angleDegrees)
            return RoleQuality(role: role, psnr: errors.map(\.psnr), angleDegrees: angles.isEmpty ? nil : angles)
        }
    }
    static func normalAngle(_ report: QualityReport) -> Double? {
        (report.error(.normal) ?? report.error(.bentNormal))?.angleDegrees
    }

    public func baseline(_ codec: BlockCompressionBaseline.Codec) -> Baseline? { baselines.first { $0.codec == codec } }
    /// How many times larger the baseline is than the neural model.
    public func ratio(_ codec: BlockCompressionBaseline.Codec) -> Double? {
        baseline(codec).map { Double($0.bytes) / Double(max(modelBytes, 1)) }
    }
    public func psnr(_ role: ChannelRole, mip: Int) -> Double? {
        guard let q = quality.first(where: { $0.role == role }), q.psnr.indices.contains(mip) else { return nil }
        return q.psnr[mip]
    }

    /// Neural when the model is ≥ 1.5× smaller than BC and its mean PSNR is within 2 dB of ASTC 4×4 (or better).
    public var verdict: (verdict: Verdict, reason: String) {
        guard let bc = baseline(.bc), let astc = baseline(.astc4x4) else {
            return (.undetermined, "BC and ASTC baselines were not measured")
        }
        guard meanPSNR.isFinite else { return (.undetermined, "the model's quality was not measured") }
        let savings = Double(bc.bytes) / Double(max(modelBytes, 1))
        let deficit = astc.meanPSNR - meanPSNR
        let small = savings >= Self.requiredSavings, close = deficit <= Self.allowedPSNRDeficit
        let sizeText = String(format: "%.2f× smaller than BC", savings)
        let psnrText = deficit > 0 ? String(format: "%.2f dB below ASTC 4×4", deficit) : String(format: "%.2f dB above ASTC 4×4", -deficit)
        switch (small, close) {
        case (true, true): return (.neural, "\(sizeText), \(psnrText)")
        case (false, true): return (.blockCompression, "only \(sizeText); needs \(String(format: "%.1f", Self.requiredSavings))×")
        case (true, false): return (.blockCompression, "\(psnrText); allowed \(String(format: "%.0f", Self.allowedPSNRDeficit)) dB")
        case (false, false): return (.blockCompression, "only \(sizeText) and \(psnrText)")
        }
    }
}

/// CSV and self-contained HTML reports over a set of materials.
public enum BatchReport {
    static let codecs: [BlockCompressionBaseline.Codec] = [.bc, .astc4x4]

    /// Union of roles in canonical order and the deepest mip chain.
    static func columns(_ records: [MaterialRecord]) -> (roles: [ChannelRole], mips: Int) {
        let roles = Set(records.flatMap(\.roles)).sorted()
        let mips = records.flatMap(\.quality).map(\.psnr.count).max() ?? 0
        return (roles, mips)
    }

    // MARK: CSV

    /// RFC 4180 CSV: one row per material, with per-role, per-mip PSNR columns.
    public static func csv(_ records: [MaterialRecord]) -> String {
        let (roles, mips) = columns(records)
        var header = ["material", "size", "roles", "density", "hidden_width", "model_bytes", "bits_per_texel", "mean_psnr_db",
                      "normal_angle_deg"]
        for codec in codecs { header += ["\(codec.csvKey)_bytes", "\(codec.csvKey)_psnr_db", "\(codec.csvKey)_ratio"] }
        header += ["training_seconds", "backend", "steps", "verdict", "reason"]
        for role in roles { for m in 0..<mips { header.append("psnr_\(role.rawValue)_mip\(m)") } }
        var lines = [header.map(csvField).joined(separator: ",")]
        for r in records {
            var row = [r.name, "\(r.size)", r.roles.map(\.rawValue).joined(separator: ";"), r.density, r.hiddenWidth.map(String.init) ?? "",
                       "\(r.modelBytes)", number(r.bitsPerTexel, 3), number(r.meanPSNR, 3), r.normalAngleDegrees.map { number($0, 3) } ?? ""]
            for codec in codecs {
                let b = r.baseline(codec)
                row += [b.map { "\($0.bytes)" } ?? "", b.map { number($0.meanPSNR, 3) } ?? "", r.ratio(codec).map { number($0, 3) } ?? ""]
            }
            let v = r.verdict
            row += [r.trainingSeconds.map { number($0, 2) } ?? "", r.backend ?? "", r.steps.map(String.init) ?? "", v.verdict.title, v.reason]
            for role in roles { for m in 0..<mips { row.append(r.psnr(role, mip: m).map { number($0, 3) } ?? "") } }
            lines.append(row.map(csvField).joined(separator: ","))
        }
        return lines.joined(separator: "\r\n") + "\r\n"
    }

    static func csvField(_ s: String) -> String {
        guard s.contains(where: { $0 == "," || $0 == "\"" || $0 == "\n" || $0 == "\r" }) else { return s }
        return "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
    static func number(_ v: Double, _ digits: Int) -> String { v.isFinite ? String(format: "%.\(digits)f", v) : "" }

    // MARK: HTML

    /// Escapes text for HTML element content and attribute values.
    public static func escape(_ s: String) -> String {
        var out = ""
        out.reserveCapacity(s.count)
        for c in s {
            switch c {
            case "&": out += "&amp;"
            case "<": out += "&lt;"
            case ">": out += "&gt;"
            case "\"": out += "&quot;"
            case "'": out += "&#39;"
            default: out.append(c)
            }
        }
        return out
    }

    static func bytes(_ n: Int) -> String { ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .binary) }

    /// A single self-contained page: inline CSS (light and dark), a sortable summary table and per-material detail.
    public static func html(_ records: [MaterialRecord], title: String = "Neural texture library report", generated: Date = Date()) -> String {
        let (roles, mips) = columns(records)
        let totalNeural = records.reduce(0) { $0 + $1.modelBytes }
        let totalBC = records.compactMap { $0.baseline(.bc)?.bytes }.reduce(0, +)
        let totalASTC = records.compactMap { $0.baseline(.astc4x4)?.bytes }.reduce(0, +)
        let neuralCount = records.filter { $0.verdict.verdict == .neural }.count
        var h = """
        <!doctype html>
        <html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
        <title>\(escape(title))</title>
        <style>
        :root { color-scheme: light dark; --bg: #f7f7f8; --fg: #1d1d1f; --muted: #6e6e73; --card: #ffffff; --line: #d9d9de;
          --accent: #0a66d8; --good: #1f8a3b; --warn: #b25000; }
        @media (prefers-color-scheme: dark) { :root { --bg: #161618; --fg: #f2f2f4; --muted: #a1a1a6; --card: #222225; --line: #3a3a3e;
          --accent: #5aa2ff; --good: #4cc36b; --warn: #ff9f45; } }
        * { box-sizing: border-box; }
        body { margin: 0; padding: 24px 16px 48px; background: var(--bg); color: var(--fg);
          font: 14px/1.45 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Arial, sans-serif; }
        main { max-width: 1200px; margin: 0 auto; }
        h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 32px 0 8px; }
        .muted { color: var(--muted); }
        .summary { display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }
        .tile { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; min-width: 150px; }
        .tile b { display: block; font-size: 18px; font-variant-numeric: tabular-nums; }
        .scroll { overflow-x: auto; background: var(--card); border: 1px solid var(--line); border-radius: 12px; }
        table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
        th, td { padding: 6px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
        th:first-child, td:first-child, td.text, th.text { text-align: left; }
        tbody tr:last-child td { border-bottom: none; }
        thead th { position: sticky; top: 0; background: var(--card); font-weight: 600; }
        #summary thead th { cursor: pointer; user-select: none; }
        #summary thead th[aria-sort="ascending"]::after { content: " \\25B2"; font-size: 10px; }
        #summary thead th[aria-sort="descending"]::after { content: " \\25BC"; font-size: 10px; }
        .neural { color: var(--good); font-weight: 600; } .blockCompression { color: var(--warn); font-weight: 600; }
        .undetermined { color: var(--muted); }
        details { background: var(--card); border: 1px solid var(--line); border-radius: 12px; margin: 8px 0; padding: 8px 12px; }
        summary { cursor: pointer; font-weight: 600; }
        footer { margin-top: 32px; font-size: 12px; }
        </style></head><body><main>
        <h1>\(escape(title))</h1>
        <p class="muted">\(records.count) material\(records.count == 1 ? "" : "s"), generated \(escape(generated.formatted(date: .abbreviated, time: .shortened))). Sizes cover the whole mip chain; PSNR is the mean over channels at mip 0.</p>
        <div class="summary">
          <div class="tile"><span class="muted">Neural total</span><b>\(escape(bytes(totalNeural)))</b></div>
          <div class="tile"><span class="muted">BC total</span><b>\(totalBC > 0 ? escape(bytes(totalBC)) : "–")</b></div>
          <div class="tile"><span class="muted">ASTC 4×4 total</span><b>\(totalASTC > 0 ? escape(bytes(totalASTC)) : "–")</b></div>
          <div class="tile"><span class="muted">Neural recommended</span><b>\(neuralCount) of \(records.count)</b></div>
        </div>
        <div class="scroll"><table id="summary"><thead><tr>
        <th class="text" data-type="text">Material</th><th data-type="num">Size</th><th class="text" data-type="text">Density</th>
        <th data-type="num">Neural</th><th data-type="num">Bits/texel</th><th data-type="num">PSNR</th><th data-type="num">Normal°</th>
        <th data-type="num">BC</th><th data-type="num">BC PSNR</th><th data-type="num">BC ratio</th>
        <th data-type="num">ASTC</th><th data-type="num">ASTC PSNR</th><th data-type="num">ASTC ratio</th>
        <th data-type="num">Train s</th><th class="text" data-type="text">Verdict</th><th class="text" data-type="text">Reason</th>
        </tr></thead><tbody>

        """
        func cell(_ value: Double?, _ text: String?) -> String {
            guard let value, value.isFinite, let text else { return "<td data-v=\"\">–</td>" }
            return "<td data-v=\"\(value)\">\(escape(text))</td>"
        }
        for r in records {
            let v = r.verdict, bc = r.baseline(.bc), astc = r.baseline(.astc4x4)
            let density = r.density + (r.hiddenWidth.map { ", h\($0)" } ?? "")
            h += "<tr><td class=\"text\" data-v=\"\(escape(r.name))\">\(escape(r.name))</td>"
            h += cell(Double(r.size), "\(r.size)²")
            h += "<td class=\"text\" data-v=\"\(escape(density))\">\(escape(density))</td>"
            h += cell(Double(r.modelBytes), bytes(r.modelBytes))
            h += cell(r.bitsPerTexel, number(r.bitsPerTexel, 2))
            h += cell(r.meanPSNR, number(r.meanPSNR, 2) + " dB")
            h += cell(r.normalAngleDegrees, r.normalAngleDegrees.map { number($0, 2) + "°" })
            h += cell(bc.map { Double($0.bytes) }, bc.map { bytes($0.bytes) })
            h += cell(bc?.meanPSNR, bc.map { number($0.meanPSNR, 2) + " dB" })
            h += cell(r.ratio(.bc), r.ratio(.bc).map { number($0, 2) + "×" })
            h += cell(astc.map { Double($0.bytes) }, astc.map { bytes($0.bytes) })
            h += cell(astc?.meanPSNR, astc.map { number($0.meanPSNR, 2) + " dB" })
            h += cell(r.ratio(.astc4x4), r.ratio(.astc4x4).map { number($0, 2) + "×" })
            h += cell(r.trainingSeconds, r.trainingSeconds.map { number($0, 1) })
            h += "<td class=\"text \(v.verdict.rawValue)\" data-v=\"\(escape(v.verdict.title))\">\(escape(v.verdict.title))</td>"
            h += "<td class=\"text\" data-v=\"\(escape(v.reason))\">\(escape(v.reason))</td></tr>\n"
        }
        h += "</tbody></table></div>\n<h2>Per channel and mip (PSNR, dB)</h2>\n"
        for r in records {
            h += "<details><summary>\(escape(r.name))</summary>\n"
            h += "<p class=\"muted\">\(escape(r.roles.map(\.title).joined(separator: ", ")))"
            if let s = r.trainingSeconds { h += " · trained in \(escape(number(s, 1))) s" }
            if let b = r.backend { h += " on \(escape(b))" }
            if let st = r.steps { h += " · \(st) steps" }
            h += "</p>\n<div class=\"scroll\"><table><thead><tr><th class=\"text\">Channel</th>"
            for m in 0..<mips { h += "<th>mip \(m)</th>" }
            h += "</tr></thead><tbody>\n"
            for role in roles where r.roles.contains(role) {
                h += "<tr><td class=\"text\">\(escape(role.title))</td>"
                let q = r.quality.first { $0.role == role }
                for m in 0..<mips {
                    if let p = r.psnr(role, mip: m) {
                        var t = number(p, 1)
                        if let a = q?.angleDegrees, a.indices.contains(m) { t += " · " + number(a[m], 2) + "°" }
                        h += "<td>\(escape(t))</td>"
                    } else { h += "<td>–</td>" }
                }
                h += "</tr>\n"
            }
            h += "</tbody></table></div></details>\n"
        }
        h += """
        <footer class="muted">Verdict: <b>Neural</b> when the model is at least \(number(MaterialRecord.requiredSavings, 1))× smaller than BC (BC7/BC5/BC4) and its mean PSNR is within \(number(MaterialRecord.allowedPSNRDeficit, 0)) dB of ASTC 4×4; <b>Block compression</b> otherwise. Written by Neural Texture Studio.</footer>
        </main>
        <script>
        (function () {
          var table = document.getElementById("summary");
          var heads = table.tHead.rows[0].cells;
          Array.prototype.forEach.call(heads, function (th, index) {
            th.addEventListener("click", function () {
              var ascending = th.getAttribute("aria-sort") !== "ascending";
              Array.prototype.forEach.call(heads, function (other) { other.removeAttribute("aria-sort"); });
              th.setAttribute("aria-sort", ascending ? "ascending" : "descending");
              var numeric = th.getAttribute("data-type") === "num";
              var body = table.tBodies[0];
              var rows = Array.prototype.slice.call(body.rows);
              rows.sort(function (a, b) {
                var x = a.cells[index].getAttribute("data-v"), y = b.cells[index].getAttribute("data-v");
                if (numeric) {
                  if (x === "" && y === "") return 0;
                  if (x === "") return 1;
                  if (y === "") return -1;
                  return ascending ? x - y : y - x;
                }
                return ascending ? x.localeCompare(y) : y.localeCompare(x);
              });
              rows.forEach(function (row) { body.appendChild(row); });
            });
          });
        })();
        </script>
        </body></html>

        """
        return h
    }

    /// Writes the HTML report and, alongside it, a CSV with the same name (or at `csv` when given).
    @discardableResult
    public static func write(_ records: [MaterialRecord], html: URL?, csv: URL?) throws -> [URL] {
        var written: [URL] = []
        if let html { try Data(self.html(records).utf8).write(to: html); written.append(html) }
        if let csv { try Data(self.csv(records).utf8).write(to: csv); written.append(csv) }
        return written
    }
}

extension BlockCompressionBaseline.Codec {
    var csvKey: String { self == .bc ? "bc" : "astc" }
}
