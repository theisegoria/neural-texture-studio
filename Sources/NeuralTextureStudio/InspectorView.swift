import Charts
import NeuralTextureKit
import SwiftUI
import UniformTypeIdentifiers

struct InspectorView: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        Form {
            ChannelsSection(document: document)
            TrainingSection(document: document)
            QualitySection(document: document)
            ComparisonSection(document: document)
            ExportSection(document: document)
        }
        .formStyle(.grouped)
    }
}

struct ChannelsSection: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        Section {
            if document.sources.isEmpty {
                Text("Opened from a model file; put the material's maps in a folder next to it, with the same name, to compare.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            ForEach(document.sources) { source in
                VStack(alignment: .leading, spacing: 4) {
                    Picker(selection: Binding(get: { source.role }, set: { studio.reassign(document, source: source.url, to: $0) })) {
                        Text("Unused").tag(ChannelRole?.none)
                        Divider()
                        ForEach(ChannelRole.allCases) { role in Label(role.title, systemImage: role.symbol).tag(ChannelRole?.some(role)) }
                    } label: {
                        Text(source.url.lastPathComponent).lineLimit(1).truncationMode(.middle).help(source.url.path)
                    }
                    .disabled(studio.trainingID == document.id)
                    if source.role == .normal || source.role == .bentNormal {
                        Toggle("DirectX normal (flip green)", isOn: Binding(get: { source.flipGreen }, set: { studio.setFlipGreen(document, source: source.url, $0) }))
                            .font(.caption)
                            .disabled(studio.trainingID == document.id)
                    }
                }
            }
        } header: {
            Text("Channels")
        } footer: {
            if document.size > 0 {
                Text("Roles were guessed from file names. Maps are trained at \(document.size) × \(document.size); others are resampled to it.")
            }
        }
    }
}

struct TrainingSection: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        let locked = studio.trainingID == document.id
        Section("Training") {
            Picker("Latent density", selection: Binding(get: { document.settings.density }, set: { document.settings.density = $0 })) {
                ForEach(LatentDensity.allCases) { d in Text("\(d.title) (\(d.divisors.a)/\(d.divisors.b))").tag(d) }
            }
            Picker("Length", selection: Binding(get: { document.length }, set: { studio.setLength(document, $0) })) {
                ForEach(TrainingLength.allCases) { Text($0.title).tag($0) }
            }
            Picker("Hidden width", selection: Binding(get: { document.settings.hiddenWidth }, set: { document.settings.hiddenWidth = $0 })) {
                Text("32 (fast decode)").tag(32)
                Text("64").tag(64)
            }
            Picker("Device", selection: Binding(get: { document.settings.backend }, set: { studio.setBackend(document, $0) })) {
                ForEach(TrainingBackend.allCases) { Text($0.title).tag($0) }
            }
            LabeledContent("Schedule", value: "\(document.settings.steps.formatted()) steps × \(document.settings.batch.formatted())")
            if document.size > 0 {
                LabeledContent("Estimated size", value: ByteCountFormatter.string(fromByteCount: Int64(estimatedBytes), countStyle: .binary))
            }
        }
        .disabled(locked)
    }

    /// Latent grids (U8) plus the network, before training.
    private var estimatedBytes: Int {
        let (a, b) = document.settings.density.divisors
        var latents = 0
        for m in 0..<NeuralTextureModel.mipCount(forSize: document.size) {
            for d in [a, b] { let c = NeuralTextureModel.cells(size: document.size, mip: m, divisor: d); latents += c * c * 8 + 68 }
        }
        let h = document.settings.hiddenWidth, o = ChannelLayout(roles: document.assignedRoles).outputs
        return latents + (25 * h + h * h + h * o) * 2 + (2 * h + o) * 4
    }
}

struct QualitySection: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        Section {
            if let report = document.report {
                let mips = min(report.mips.count, 4)
                Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 6) {
                    GridRow {
                        Text("dB").foregroundStyle(.secondary).gridColumnAlignment(.leading)
                        ForEach(0..<mips, id: \.self) { m in Text("mip \(m)").foregroundStyle(.secondary) }
                    }
                    Divider()
                    ForEach(report.roles) { role in
                        GridRow {
                            Text(role.shortTitle).gridColumnAlignment(.leading)
                            ForEach(0..<mips, id: \.self) { m in
                                let e = report.error(role, mip: m)
                                Text(e.map { String(format: "%.1f", $0.psnr) } ?? "–")
                                    .foregroundStyle(color(e?.psnr))
                                    .help(e?.angleDegrees.map { String(format: "Mean normal angle error %.2f°", $0) } ?? "")
                            }
                        }
                    }
                }
                .font(.callout.monospacedDigit())
                if let n = report.error(.normal) ?? report.error(.bentNormal), let angle = n.angleDegrees {
                    LabeledContent("Normal angle error (mip 0)", value: String(format: "%.2f°", angle))
                }
                LabeledContent("Mean PSNR (mip 0)", value: String(format: "%.2f dB", report.meanPSNR()))
            } else {
                Text(document.state == .training ? "Measured when training finishes." : "Train to measure per-channel, per-mip error.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        } header: {
            Text("Quality")
        } footer: {
            Text("PSNR in each map's stored domain (peak 1). Hover a value for the normal angle error.")
        }
    }

    private func color(_ psnr: Double?) -> Color {
        guard let psnr else { return .secondary }
        return psnr >= 40 ? .primary : psnr >= 34 ? .orange : .red
    }
}

struct ComparisonSection: View {
    let document: MaterialDocument

    struct Bar: Identifiable { var name: String; var bytes: Int; var psnr: Double?; var id: String { name } }

    var body: some View {
        Section {
            let bars = self.bars
            if bars.isEmpty {
                HStack { ProgressView().controlSize(.small); Text("Encoding BC and ASTC baselines…").foregroundStyle(.secondary) }
            } else {
                Chart(bars) { bar in
                    BarMark(x: .value("Size", Double(bar.bytes) / 1_048_576), y: .value("Codec", bar.name))
                        .foregroundStyle(bar.name.hasPrefix("Neural") ? AnyShapeStyle(.tint) : AnyShapeStyle(.gray.opacity(0.6)))
                        .annotation(position: .trailing) {
                            Text(ByteCountFormatter.string(fromByteCount: Int64(bar.bytes), countStyle: .binary)).font(.caption2).foregroundStyle(.secondary)
                        }
                }
                .chartXAxisLabel("MiB, whole mip chain")
                .frame(height: 110)
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 5) {
                    GridRow {
                        Text("").gridColumnAlignment(.leading)
                        Text("Size").foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                        Text("PSNR").foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                        Text("Ratio").foregroundStyle(.secondary).gridColumnAlignment(.trailing)
                    }
                    ForEach(bars) { bar in
                        GridRow {
                            Text(bar.name)
                            Text(ByteCountFormatter.string(fromByteCount: Int64(bar.bytes), countStyle: .binary))
                            Text(bar.psnr.map { String(format: "%.1f dB", $0) } ?? "–")
                            Text(ratio(bar))
                        }
                    }
                }
                .font(.callout.monospacedDigit())
            }
        } header: {
            Text("Against block compression")
        } footer: {
            Text("BC: BC7 colour and packed scalars, BC5 normals, BC4 single scalars. ASTC 4x4 for everything. Encoded with the system's ImageIO encoders; PSNR is the mean over channels at mip 0.")
        }
    }

    private var bars: [Bar] {
        var result: [Bar] = []
        if let model = document.model { result.append(Bar(name: "Neural (\(model.density?.title ?? "custom"))", bytes: model.payloadBytes, psnr: document.report?.meanPSNR())) }
        for codec in BlockCompressionBaseline.Codec.allCases {
            if let b = document.baselines[codec] { result.append(Bar(name: codec.title, bytes: b.bytes, psnr: b.report.meanPSNR())) }
        }
        return document.baselines.isEmpty ? [] : result
    }

    private func ratio(_ bar: Bar) -> String {
        guard let model = document.model else { return "–" }
        return String(format: "%.2f×", Double(bar.bytes) / Double(model.payloadBytes))
    }
}

struct ExportSection: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        Section {
            Button { ExportPanels.model(studio, document) } label: { Label("Export Neural Texture…", systemImage: "square.and.arrow.up") }
                .disabled(document.model == nil)
            Button { ExportPanels.decodedPNGs(studio, document) } label: { Label("Export Decoded Maps…", systemImage: "photo.stack") }
                .disabled(document.model == nil || document.decoded.isEmpty)
            Button { ExportPanels.decoder(studio) } label: { Label("Export Reference Decoder…", systemImage: "chevron.left.forwardslash.chevron.right") }
            if let model = document.model {
                LabeledContent("Payload", value: ByteCountFormatter.string(fromByteCount: Int64(model.payloadBytes), countStyle: .binary))
                LabeledContent("Bits per texel", value: String(format: "%.2f (all channels)", model.bitsPerTexel))
            }
        } header: {
            Text("Export")
        } footer: {
            Text(".ntex is an open container. The reference decoder is a Metal shader and a single-file C header any engine can drop in, with the format specification.")
        }
    }
}

@MainActor enum ExportPanels {
    static func model(_ studio: StudioModel, _ doc: MaterialDocument) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(doc.name).\(NTEXFormat.fileExtension)"
        panel.allowedContentTypes = [UTType(filenameExtension: NTEXFormat.fileExtension) ?? .data]
        if panel.runModal() == .OK, let url = panel.url { studio.exportModel(doc, to: url) }
    }
    static func decodedPNGs(_ studio: StudioModel, _ doc: MaterialDocument) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.canCreateDirectories = true
        panel.prompt = "Export Here"
        panel.message = "Choose a folder for the decoded mip-0 maps"
        if panel.runModal() == .OK, let url = panel.url { studio.exportDecodedPNGs(doc, to: url.appending(path: "\(doc.name) (decoded)")) }
    }
    static func decoder(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.canCreateDirectories = true
        panel.prompt = "Export Here"
        panel.message = "Choose a folder for ntex_decode.metal, ntex_decoder.h and NTEX_FORMAT.md"
        if panel.runModal() == .OK, let url = panel.url { studio.exportDecoder(to: url.appending(path: "NTEX Decoder")) }
    }
}
