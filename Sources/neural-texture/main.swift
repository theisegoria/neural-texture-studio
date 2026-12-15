import Foundation
import NeuralTextureKit

let usage = """
neural-texture: random-access neural texture compression for PBR materials

USAGE
  neural-texture demo <folder> [--size N] [--seed N]
      Writes the procedural demo material's nine maps as PNGs.
  neural-texture scan <folder>
      Lists a folder's images and the channel role guessed for each.
  neural-texture train <folder> [-o model.ntex] [options]
      Trains a model for the material in <folder> (roles from file names).
        --preset quality-plus|quality|balanced|compact   density and width together (Quality+ = 2/4, width 64)
        --density quality|balanced|compact   latent density (default quality, 2/4)
        --length preview|standard|thorough   training length (default standard)
        --steps N --batch N --seed N         explicit schedule
        --hidden 32|64                       hidden-layer width (default 32)
        --balance γ                          adaptive mip/channel balance exponent (default 0.5, 0 = off)
        --backend auto|gpu|cpu               (default auto)
        --share-mip-pairs                    odd mips sample the even mip's latent grids (about 20 % fewer
                                             latents; stored exactly in .ntexbc 1.1, resampled for .ntex)
        --tile N                             page targets by N x N tiles (default: 1024 from 4096 up; 0 = never)
        --tile-steps 1|2|4                   consecutive steps per tile (default 4, ignored when unpaged)
        --max-size N                         train at most N x N (power of two)
        --role file=role                     override a guessed role (repeatable)
        --flip-green file                    treat a normal map as DirectX (-Y)
        --weight role=value                  loss weight of a role, e.g. normal=2 (repeatable)
        --max-bytes N                        pick the largest density/hidden width whose payload fits N bytes
                                             (accepts 512K, 2M, 1.5MB; binary multiples)
        --min-psnr dB                        train CPU previews from the most compact configuration upward and
                                             use the first whose mean mip-0 PSNR reaches dB (previews
                                             underestimate final quality; combine with --max-bytes as a cap)
        --compare                            also measure BC and ASTC 4x4 baselines
        --report report.json                 write the metrics as JSON
        --bc-latents bc5|rgba8               also write <output>.ntexbc: latents as (block-compressed) textures
                                             with a one-hidden-layer inline decoder (see NTEXBC_FORMAT.md)
        --bc-steps N --bc-hidden N           export fit length (default 3000) and decoder width (default 64)
  neural-texture batch <folder>... -o <output folder> [train options] [--report-html r.html] [--report-csv r.csv]
      Trains every material folder in turn; the report options (which imply --compare) write a library report.
  neural-texture report <receipt.json>... [--report-html r.html] [--report-csv r.csv]
      Builds a library report from JSON receipts (default report.html and report.csv).
  neural-texture export-bc <model.ntex> <material folder> [-o model.ntexbc] [--bc-latents bc5|rgba8] [--bc-steps N] [--bc-hidden N]
      Converts a trained model into a block-latent .ntexbc (fits the decoder to the compressed latents).
  neural-texture inspect <model.ntex|model.ntexbc> [--material <folder>]
      Prints the model's layout and size; with --material, its error against the source.
  neural-texture decode <model.ntex> <output folder> [--mip N]
      Decodes every channel of one mip to PNG.
  neural-texture export-decoder <folder>
      Writes the reference decoder (Metal shader, C header) and the format specification.

Roles: \(ChannelRole.allCases.map(\.rawValue).joined(separator: ", "))
"""

struct Failure: Error { var message: String }

var args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first else { print(usage); exit(0) }
args.removeFirst()

@MainActor func option(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    let value = args[i + 1]
    args.removeSubrange(i...i + 1)
    return value
}
@MainActor func options(_ name: String) -> [String] {
    var values: [String] = []
    while let v = option(name) { values.append(v) }
    return values
}
@MainActor func flag(_ name: String) -> Bool {
    guard let i = args.firstIndex(of: name) else { return false }
    args.remove(at: i); return true
}
func url(_ path: String) -> URL { URL(filePath: (path as NSString).expandingTildeInPath) }
func format(bytes: Int) -> String { ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .binary) }
func pad(_ s: String, _ n: Int) -> String { s.count >= n ? s : s + String(repeating: " ", count: n - s.count) }
func fixed(_ v: Double, _ digits: Int = 2) -> String { String(format: "%.\(digits)f", v) }

func printReport(_ report: QualityReport, mips: Int? = nil) {
    let count = min(mips ?? report.mips.count, report.mips.count)
    print("  " + pad("channel", 20) + (0..<count).map { pad("mip \($0)", 18) }.joined())
    for role in report.roles {
        var line = "  " + pad(role.title, 20)
        for m in 0..<count {
            guard let e = report.error(role, mip: m) else { continue }
            var cell = "\(fixed(e.psnr, 1)) dB"
            if let a = e.angleDegrees { cell += " \(fixed(a, 2))°" }
            line += pad(cell, 18)
        }
        print(line)
    }
}

struct TrainOptions {
    var density = LatentDensity.quality
    var length = TrainingLength.standard
    var steps: Int?, batch: Int?, seed: UInt64?
    var hidden = 32
    var balance: Float?
    var backend = TrainingBackend.automatic
    var maxSize: Int?
    var compare = false
    var report: URL?
    var roleOverrides: [String: ChannelRole] = [:]
    var flips: Set<String> = []
    var weights: [ChannelRole: Float] = [:]
    var maxBytes: Int?
    var minPSNR: Double?
    var blockLatents: BlockLatentSettings?
    var shareMipPairs = false
    var tiling: Int?
    var tileSteps: TrainingSettings.TileSteps?

    @MainActor static func parse() throws -> TrainOptions {
        var o = TrainOptions()
        if let p = option("--preset") {
            guard let v = QualityPreset(rawValue: p) else { throw Failure(message: "unknown preset \(p) (quality-plus, quality, balanced, compact)") }
            o.density = v.density; o.hidden = v.hiddenWidth
        }
        if let d = option("--density") { guard let v = LatentDensity(rawValue: d) else { throw Failure(message: "unknown density \(d)") }; o.density = v }
        if let l = option("--length") { guard let v = TrainingLength(rawValue: l) else { throw Failure(message: "unknown length \(l)") }; o.length = v }
        o.steps = option("--steps").flatMap(Int.init); o.batch = option("--batch").flatMap(Int.init)
        o.seed = option("--seed").flatMap { UInt64($0) }
        if let h = option("--hidden").flatMap(Int.init) { o.hidden = h }
        o.balance = option("--balance").flatMap(Float.init)
        if let b = option("--backend") {
            switch b {
            case "auto", "automatic": o.backend = .automatic
            case "gpu": o.backend = .gpu
            case "cpu": o.backend = .cpu
            default: throw Failure(message: "unknown backend \(b)")
            }
        }
        o.maxSize = option("--max-size").flatMap(Int.init)
        o.compare = flag("--compare")
        o.report = option("--report").map(url)
        o.blockLatents = try blockLatentSettings(required: false)
        o.shareMipPairs = flag("--share-mip-pairs")
        if let t = option("--tile") {
            guard let v = Int(t), v >= 0 else { throw Failure(message: "--tile expects a tile extent in texels (0 = never page)") }
            o.tiling = v
        }
        if args.contains("--tile-steps") {
            guard let text = option("--tile-steps"), let n = Int(text),
                  let steps = TrainingSettings.TileSteps(rawValue: n), !args.contains("--tile-steps") else {
                throw Failure(message: "--tile-steps expects a single value of 1, 2 or 4")
            }
            o.tileSteps = steps
        }
        for pair in options("--role") {
            let parts = pair.split(separator: "=", maxSplits: 1).map(String.init)
            guard parts.count == 2, let role = ChannelRole(rawValue: parts[1]) else {
                throw Failure(message: "--role expects file=role")
            }
            o.roleOverrides[parts[0]] = role
        }
        o.flips = Set(options("--flip-green"))
        for pair in options("--weight") {
            let parts = pair.split(separator: "=", maxSplits: 1).map(String.init)
            guard parts.count == 2, let role = ChannelRole(rawValue: parts[0]), let w = Float(parts[1]), w.isFinite, w >= 0 else {
                throw Failure(message: "--weight expects role=value with a non-negative value, e.g. normal=2")
            }
            o.weights[role] = w
        }
        if let b = option("--max-bytes") {
            guard let v = SizeTarget.parseBytes(b) else { throw Failure(message: "--max-bytes expects a size such as 524288, 512K or 2M") }
            o.maxBytes = v
        }
        if let p = option("--min-psnr") {
            guard let v = Double(p) else { throw Failure(message: "--min-psnr expects a number of dB") }
            o.minPSNR = v
        }
        return o
    }

    func settings(size: Int) -> TrainingSettings {
        var s = TrainingSettings(density: density, quality: length, size: size, backend: backend)
        s.hiddenWidth = hidden
        if let balance { s.adaptiveBalance = balance }
        if let batch { s.batch = batch; s.steps = length.steps(size: size, batch: batch) }
        if let steps { s.steps = steps }
        if let seed { s.seed = seed }
        s.roleWeights = weights
        if shareMipPairs { s.mipPairSharing = true }
        s.tiling = tiling
        s.tileSteps = tileSteps
        return s
    }
}

func loadMaterial(_ folder: URL, _ o: TrainOptions) throws -> MaterialTarget {
    var sources = try ChannelDetection.scan(folder: folder)
    for i in sources.indices {
        let name = sources[i].url.lastPathComponent
        if let role = o.roleOverrides[name] {
            for j in sources.indices where sources[j].role == role { sources[j].role = nil }
            sources[i].role = role
        }
        if o.flips.contains(name) { sources[i].flipGreen = true }
    }
    for s in sources { print("  \(pad(s.url.lastPathComponent, 36)) \(s.roles.isEmpty ? "(unassigned)" : s.roles.map(\.title).joined(separator: " + "))\(s.flipGreen ? " (DirectX green)" : "")") }
    return try MaterialImporter.makeTarget(name: folder.lastPathComponent, sources: sources, sizeLimit: o.maxSize)
}

@discardableResult
func train(folder: URL, output: URL, _ o: TrainOptions) throws -> MaterialRecord {
    print("Material \(folder.lastPathComponent)")
    let target = try loadMaterial(folder, o)
    var settings = o.settings(size: target.size)
    try fitSize(target: target, settings: &settings, o)
    let plan = TrainingMemoryPlan(target: target, settings: settings)
    print("Memory \(plan.summary)")
    if let tile = plan.tileSize {
        print("Paging \(tile)×\(tile), steps per tile \(settings.stepsPerTile.rawValue), seed \(settings.seed)")
    }
    let trainer = try NeuralTextureTrainer(target: target, settings: settings)
    print("Training \(target.size)x\(target.size), \(target.layout.roles.count) channels (\(target.outputs) outputs), \(settings.density.title) \(settings.density.detail), \(settings.steps) steps x \(settings.batch) on \(trainer.backendName)")
    let started = Date()
    var lastLine = Date.distantPast
    let model = try trainer.train(reportEvery: 25) { p in
        if Date().timeIntervalSince(lastLine) > 2 || p.step == p.steps {
            lastLine = Date()
            let eta = p.elapsed / max(p.fraction, 1e-6) - p.elapsed
            print("  step \(pad("\(p.step)/\(p.steps)", 14)) loss \(String(format: "%.3e", p.loss))  \(fixed(p.samplesPerSecond / 1e6, 2))M texels/s  eta \(Int(eta)) s\(p.quantizationAware ? "  (quantization-aware)" : "")")
        }
        return .proceed
    }
    let seconds = Date().timeIntervalSince(started)
    try NTEXFormat.write(model, to: output)
    let report = QualityReport.measure(model: model, against: target)
    print("Wrote \(output.path) (\(format(bytes: model.payloadBytes)), \(fixed(model.bitsPerTexel)) bits per texel for all channels) in \(fixed(seconds, 1)) s")
    printReport(report, mips: 4)
    print("  mean mip-0 PSNR \(fixed(report.meanPSNR(), 2)) dB")
    if model.sharesMipPairs {
        let stored = QualityReport.measure(model: model.materializingSharedGrids(), against: target)
        print("  shared mip-pair grids: the .ntex file holds them resampled per mip (mip 1 PSNR \(fixed(stored.meanPSNR(mip: 1), 2)) dB against \(fixed(report.meanPSNR(mip: 1), 2)) dB shared); --bc-latents stores them exactly")
    }
    var baselines: [BlockCompressionBaseline] = []
    if o.compare {
        for codec in BlockCompressionBaseline.Codec.allCases {
            let b = try BlockCompressionBaseline.measure(target, codec: codec)
            baselines.append(b)
            print("\(codec.title): \(format(bytes: b.bytes)) (\(fixed(Double(b.bytes) / Double(model.payloadBytes)))x the neural model), mean mip-0 PSNR \(fixed(b.report.meanPSNR(), 2)) dB")
            printReport(b.report, mips: 1)
        }
    }
    if let path = o.report {
        let receipt = TrainingReceipt(material: target.name, size: target.size, density: settings.density.rawValue, steps: trainer.step,
                                      batch: settings.batch, backend: trainer.backendName, seconds: seconds, modelBytes: model.payloadBytes,
                                      bitsPerTexel: model.bitsPerTexel, meanPSNR: report.meanPSNR(), report: report,
                                      baselines: baselines.map { .init(codec: $0.codec.title, bytes: $0.bytes, meanPSNR: $0.report.meanPSNR(), report: $0.report) },
                                      hiddenWidth: settings.hiddenWidth,
                                      roleWeights: settings.roleWeights.isEmpty ? nil : Dictionary(uniqueKeysWithValues: settings.roleWeights.map { ($0.key.rawValue, $0.value) }))
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(receipt).write(to: path)
        print("Wrote \(path.path)")
    }
    if let bc = o.blockLatents {
        try exportBlockLatents(model, target: target, settings: bc, to: output.deletingPathExtension().appendingPathExtension(BlockLatentFormat.fileExtension))
    }
    let record = MaterialRecord(model: model, report: report, baselines: baselines, trainingSeconds: seconds, backend: trainer.backendName, steps: trainer.step)
    if o.compare { let v = record.verdict; print("  verdict: \(v.verdict.title) (\(v.reason))") }
    return record
}

/// --bc-latents / --bc-steps / --bc-hidden; nil when no codec is given and none is required.
@MainActor func blockLatentSettings(required: Bool) throws -> BlockLatentSettings? {
    let codecName = option("--bc-latents")
    let steps = option("--bc-steps").flatMap(Int.init), hidden = option("--bc-hidden").flatMap(Int.init)
    guard codecName != nil || required else { return nil }
    var s = BlockLatentSettings()
    if let codecName {
        guard let codec = LatentCodec(name: codecName) else { throw Failure(message: "unknown latent codec \(codecName) (bc5, rgba8)") }
        s.codec = codec
    }
    if let steps { s.steps = steps }
    if let hidden { guard (1...64).contains(hidden) else { throw Failure(message: "--bc-hidden must be 1 to 64") }; s.hiddenWidth = hidden }
    return s
}

/// Fits and writes a .ntexbc next to (or instead of) the .ntex, printing its size and quality.
func exportBlockLatents(_ model: NeuralTextureModel, target: MaterialTarget, settings: BlockLatentSettings, to output: URL) throws {
    print("Fitting block latents (\(settings.codec.title), hidden \(settings.hiddenWidth), \(settings.steps) steps x \(settings.batch))")
    let started = Date()
    let export = try BlockLatentExporter.export(model, target: target, settings: settings)
    try BlockLatentFormat.write(export.model, to: output)
    print("Wrote \(output.path) (\(format(bytes: export.model.payloadBytes)), \(fixed(export.model.bitsPerTexel)) bits per texel) in \(fixed(Date().timeIntervalSince(started), 1)) s")
    printReport(export.report, mips: 4)
    print("  mean mip-0 PSNR \(fixed(export.report.meanPSNR(), 2)) dB")
}

/// Applies --max-bytes / --min-psnr to the settings.
func fitSize(target: MaterialTarget, settings: inout TrainingSettings, _ o: TrainOptions) throws {
    if let minimum = o.minPSNR {
        print("Searching for the smallest configuration reaching \(fixed(minimum, 1)) dB (CPU previews; they underestimate final quality)")
        let result = try SizeTarget.search(target: target, minimumPSNR: minimum, budget: o.maxBytes, base: settings) { t in
            print("  \(pad(t.configuration.density.title + " h\(t.configuration.hiddenWidth)", 14)) \(pad(format(bytes: t.configuration.bytes), 12)) preview \(fixed(t.meanPSNR, 2)) dB in \(fixed(t.seconds, 1)) s")
            return .proceed
        }
        guard let chosen = result.chosen else { throw Failure(message: "no configuration fits \(format(bytes: o.maxBytes ?? 0))") }
        chosen.configuration.apply(to: &settings)
        print(result.metTarget ? "  chose \(chosen.configuration.density.title), hidden \(chosen.configuration.hiddenWidth)"
                               : "  no configuration reached the bound; using the best preview, \(chosen.configuration.density.title), hidden \(chosen.configuration.hiddenWidth)")
    } else if let budget = o.maxBytes {
        let layout = target.layout
        guard let best = SizeTarget.best(size: target.size, layout: layout, budget: budget) else {
            let smallest = SizeTarget.configurations(size: target.size, layout: layout).first!
            throw Failure(message: "nothing fits \(format(bytes: budget)); the smallest configuration is \(format(bytes: smallest.bytes))")
        }
        best.apply(to: &settings)
        print("Size target \(format(bytes: budget)): \(best.density.title), hidden \(best.hiddenWidth) (\(format(bytes: best.bytes)))")
    }
}

func writeReport(_ records: [MaterialRecord], html: URL?, csv: URL?) throws {
    for file in try BatchReport.write(records, html: html, csv: csv) { print("Wrote \(file.path)") }
    for r in records { let v = r.verdict; print("  \(pad(r.name, 24)) \(pad(v.verdict.title, 18)) \(v.reason)") }
}

do {
    switch command {
    case "demo":
        let size = option("--size").flatMap(Int.init) ?? 512
        let seed = option("--seed").flatMap { UInt64($0) } ?? 7
        guard let path = args.first else { throw Failure(message: "demo needs a folder") }
        try DemoMaterial.write(to: url(path), size: size, seed: seed)
        print("Wrote the \(DemoMaterial.name) demo (\(size)x\(size), nine maps) to \(path)")
    case "scan":
        guard let path = args.first else { throw Failure(message: "scan needs a folder") }
        for s in try ChannelDetection.scan(folder: url(path)) {
            print("\(pad(s.url.lastPathComponent, 40)) \(s.roles.isEmpty ? "-" : s.roles.map(\.rawValue).joined(separator: "+"))\(s.flipGreen ? " (DirectX green)" : "")")
        }
    case "train":
        let output = option("-o")
        let o = try TrainOptions.parse()
        guard let path = args.first else { throw Failure(message: "train needs a material folder") }
        let folder = url(path)
        try train(folder: folder, output: output.map(url) ?? folder.deletingLastPathComponent().appending(path: folder.lastPathComponent + ".ntex"), o)
    case "batch":
        guard let out = option("-o") else { throw Failure(message: "batch needs -o <output folder>") }
        let html = option("--report-html").map(url), csv = option("--report-csv").map(url)
        var o = try TrainOptions.parse()
        if html != nil || csv != nil { o.compare = true }
        try FileManager.default.createDirectory(at: url(out), withIntermediateDirectories: true)
        var records: [MaterialRecord] = []
        for (i, path) in args.enumerated() {
            print("[\(i + 1)/\(args.count)]", terminator: " ")
            let folder = url(path)
            var each = o
            each.report = o.report == nil ? nil : url(out).appending(path: folder.lastPathComponent + ".json")
            records.append(try train(folder: folder, output: url(out).appending(path: folder.lastPathComponent + ".ntex"), each))
        }
        if html != nil || csv != nil { try writeReport(records, html: html, csv: csv) }
    case "report":
        var html = option("--report-html").map(url), csv = option("--report-csv").map(url)
        if html == nil && csv == nil { html = url("report.html"); csv = url("report.csv") }
        guard !args.isEmpty else { throw Failure(message: "report needs one or more JSON receipts") }
        let decoder = JSONDecoder()
        let records = try args.map { path -> MaterialRecord in
            let data = try Data(contentsOf: url(path))
            if let receipt = try? decoder.decode(TrainingReceipt.self, from: data) { return MaterialRecord(receipt: receipt) }
            if let record = try? decoder.decode(MaterialRecord.self, from: data) { return record }
            throw Failure(message: "\(path) is not a training receipt")
        }
        try writeReport(records, html: html, csv: csv)
    case "export-bc":
        let output = option("-o").map(url)
        let settings = try blockLatentSettings(required: true)!
        guard args.count >= 2 else { throw Failure(message: "export-bc needs a .ntex file and its material folder") }
        let source = url(args[0])
        let model = try NTEXFormat.read(source)
        let target = try loadMaterial(url(args[1]), TrainOptions(maxSize: model.size))
        try exportBlockLatents(model, target: target, settings: settings,
                               to: output ?? source.deletingPathExtension().appendingPathExtension(BlockLatentFormat.fileExtension))
    case "inspect":
        let material = option("--material")
        guard let path = args.first else { throw Failure(message: "inspect needs a .ntex or .ntexbc file") }
        if url(path).pathExtension.lowercased() == BlockLatentFormat.fileExtension {
            let model = try BlockLatentFormat.read(url(path))
            print("\(model.name): \(model.size)x\(model.size), \(model.mips) mips, \(model.codec.title) latents (\(model.levels.count) textures), divisors \(model.aDivisor)/\(model.bDivisor), one hidden layer of \(model.hiddenWidth)")
            print("Channels: " + model.layout.entries.map { "\($0.role.rawValue)[\($0.firstOutput)..<\($0.firstOutput + $0.components)]" }.joined(separator: " "))
            print("Payload \(format(bytes: model.payloadBytes)), \(fixed(model.bitsPerTexel)) bits per texel")
            if let material {
                let target = try loadMaterial(url(material), TrainOptions(maxSize: model.size))
                printReport(QualityReport.measure(decoded: model.decodeChain(), against: target.mipChain()))
            }
            break
        }
        let model = try NTEXFormat.read(url(path))
        print("\(model.name): \(model.size)x\(model.size), \(model.mips) mips, divisors \(model.aDivisor)/\(model.bDivisor), hidden \(model.hiddenWidth)")
        print("Channels: " + model.layout.entries.map { "\($0.role.rawValue)[\($0.firstOutput)..<\($0.firstOutput + $0.components)]" }.joined(separator: " "))
        print("Payload \(format(bytes: model.payloadBytes)), \(fixed(model.bitsPerTexel)) bits per texel")
        if let material {
            let target = try loadMaterial(url(material), TrainOptions())
            printReport(QualityReport.measure(model: model, against: target))
        }
    case "decode":
        let mip = option("--mip").flatMap(Int.init) ?? 0
        guard args.count >= 2 else { throw Failure(message: "decode needs a .ntex file and an output folder") }
        let model = try NTEXFormat.read(url(args[0]))
        guard mip < model.mips else { throw Failure(message: "the model has \(model.mips) mips") }
        let folder = url(args[1])
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let decoded = model.decodeMip(mip), extent = model.size >> mip
        for role in model.layout.roles {
            let file = folder.appending(path: "\(model.name)_\(role.rawValue)_mip\(mip).png")
            try TextureImage.writePNG(rgba: model.decodedRGBA(mip: mip, role: role, decoded: decoded), width: extent, height: extent,
                                      to: file, bitDepth: role == .height ? 16 : 8, channels: role.components == 1 ? 1 : 3)
            print("Wrote \(file.path)")
        }
    case "export-decoder":
        guard let path = args.first else { throw Failure(message: "export-decoder needs a folder") }
        for file in try ReferenceDecoder.export(to: url(path)) { print("Wrote \(file.path)") }
    case "help", "--help", "-h":
        print(usage)
    default:
        throw Failure(message: "unknown command \(command)\n\n\(usage)")
    }
} catch let failure as Failure {
    FileHandle.standardError.write(Data("error: \(failure.message)\n".utf8))
    exit(1)
} catch {
    FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
    exit(1)
}
