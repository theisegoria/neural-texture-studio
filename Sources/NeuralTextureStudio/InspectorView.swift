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

struct TrainingSection: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument
    @State private var budgetMiB: Double = 1
    @State private var fitMessage: String?

    var body: some View {
        let locked = studio.trainingID == document.id
        Section("Training") {
            Picker("Preset", selection: Binding(get: { QualityPreset(density: document.settings.density, hiddenWidth: document.settings.hiddenWidth) },
                                                set: { if let p = $0 { p.apply(to: &document.settings) } })) {
                ForEach(QualityPreset.allCases) { p in Text("\(p.title) (\(p.detail))").tag(QualityPreset?.some(p)) }
                if QualityPreset(density: document.settings.density, hiddenWidth: document.settings.hiddenWidth) == nil {
                    Text("Custom").tag(QualityPreset?.none)
                }
            }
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
            Toggle("Share mip-pair grids", isOn: Binding(get: { document.settings.sharesMipPairs },
                                                         set: { document.settings.mipPairSharing = $0 ? true : nil }))
                .help("Odd mips sample the even mip's latent grids: about 20 % fewer latent bytes and sharper odd mips. Block-compressed (.ntexbc) exports store them exactly; .ntex files hold them resampled per mip.")
            LabeledContent("Schedule", value: "\(document.settings.steps.formatted()) steps × \(document.settings.batch.formatted())")
            if document.size > 0 {
                LabeledContent("Estimated size", value: ByteCountFormatter.string(fromByteCount: Int64(estimatedBytes), countStyle: .binary))
                let plan = TrainingMemoryPlan(size: document.size, outputs: ChannelLayout(roles: document.assignedRoles).outputs,
                                              settings: document.settings)
                TrainingMemoryRow(plan: plan, sharing: document.settings.sharesMipPairs,
                                  shareMipPairs: { document.settings.mipPairSharing = true })
                if plan.tileSize != nil {
                    Picker("Steps per tile", selection: Binding(get: { document.settings.stepsPerTile },
                                                                set: { document.settings.tileSteps = $0 == .four ? nil : $0 })) {
                        ForEach(TrainingSettings.TileSteps.allCases, id: \.self) { steps in
                            Text(String(steps.rawValue)).tag(steps)
                        }
                    }
                    .help("Fewer steps rotate through the tiles sooner and require more frequent target uploads.")
                }
                fitToSize
            }
            if !document.assignedRoles.isEmpty {
                ChannelEmphasis(document: document)
            }
        }
        .disabled(locked)
    }

    /// Exact payload bytes (latent grids and network) of the current configuration.
    private var estimatedBytes: Int {
        SizeTarget.payloadBytes(size: document.size, layout: ChannelLayout(roles: document.assignedRoles),
                                density: document.settings.density, hiddenWidth: document.settings.hiddenWidth)
    }

    @ViewBuilder private var fitToSize: some View {
        LabeledContent("Fit to size") {
            HStack(spacing: 6) {
                TextField("Budget", value: $budgetMiB, format: .number.precision(.fractionLength(0...3)))
                    .multilineTextAlignment(.trailing)
                    .labelsHidden()
                    .accessibilityLabel("Size budget in mebibytes")
                    .onSubmit(applyBudget)
                Text("MiB").foregroundStyle(.secondary).accessibilityHidden(true)
                Button("Apply", action: applyBudget)
                    .buttonStyle(.glass)
            }
        }
        .help("Picks the largest latent density and hidden width whose payload fits the budget (1 MiB = 1,048,576 bytes).")
        if let fitMessage {
            Text(fitMessage).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func applyBudget() {
        let layout = ChannelLayout(roles: document.assignedRoles)
        let budget = Int((max(budgetMiB, 0) * 1_048_576).rounded(.down))
        let format = { (n: Int) in ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .binary) }
        if let best = SizeTarget.best(size: document.size, layout: layout, budget: budget) {
            document.settings.density = best.density
            document.settings.hiddenWidth = best.hiddenWidth
            fitMessage = "\(best.density.title), hidden \(best.hiddenWidth): \(format(best.bytes))."
        } else if let smallest = SizeTarget.configurations(size: document.size, layout: layout).first {
            fitMessage = "Nothing fits; the smallest configuration is \(format(smallest.bytes))."
        }
    }
}

/// Per-role loss weights (`TrainingSettings.roleWeights`).
struct ChannelEmphasis: View {
    let document: MaterialDocument
    @State private var expanded = false

    static let steps: [(Float, String)] = [(0.25, "¼×"), (0.5, "½×"), (1, "1×"), (2, "2×"), (4, "4×")]

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            ForEach(document.assignedRoles) { role in
                Picker(selection: binding(role)) {
                    ForEach(Self.steps, id: \.0) { step in Text(step.1).tag(step.0) }
                    if !Self.steps.contains(where: { $0.0 == document.settings.weight(for: role) }) {
                        Text(String(format: "%.2g×", document.settings.weight(for: role))).tag(document.settings.weight(for: role))
                    }
                } label: {
                    Label(role.title, systemImage: role.symbol)
                }
                .pickerStyle(.menu)
            }
            HStack {
                Menu("Presets") {
                    Button("Balanced") { document.settings.roleWeights = [:] }
                    Button("Shading first") { document.settings.roleWeights = Self.shadingFirst(document.assignedRoles) }
                }
                .fixedSize()
                Spacer()
                Button("Reset") { document.settings.roleWeights = [:] }
                    .disabled(document.settings.roleWeights.isEmpty)
            }
        } label: {
            LabeledContent("Channel emphasis", value: summary)
        }
        .help("Loss weight per channel: emphasized channels get more of the model's capacity, at the others' expense.")
    }

    private var summary: String {
        let changed = document.assignedRoles.filter { document.settings.weight(for: $0) != 1 }
        return changed.isEmpty ? "Balanced" : "\(changed.count) adjusted"
    }

    private func binding(_ role: ChannelRole) -> Binding<Float> {
        Binding(get: { document.settings.weight(for: role) },
                set: { document.settings.roleWeights[role] = $0 == 1 ? nil : $0 })
    }

    /// Normals and roughness drive shading most, emissive least.
    static func shadingFirst(_ roles: [ChannelRole]) -> [ChannelRole: Float] {
        var weights: [ChannelRole: Float] = [:]
        for role in roles {
            switch role {
            case .normal, .bentNormal, .roughness: weights[role] = 2
            case .emissive: weights[role] = 0.5
            default: break
            }
        }
        return weights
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
                        .annotation(position: .top, alignment: .leading, spacing: 2) {
                            Text("\(bar.name) · \(ByteCountFormatter.string(fromByteCount: Int64(bar.bytes), countStyle: .binary))")
                                .font(.caption2).foregroundStyle(.secondary)
                        }
                }
                // Names sit above each bar: the default category axis drew them over the bars in a narrow inspector.
                .chartYAxis(.hidden)
                .chartXAxisLabel("MiB, whole mip chain")
                .frame(height: 150)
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
            BlockLatentExportRow(document: document)
            Button { ExportPanels.decodedPNGs(studio, document) } label: { Label("Export Decoded Maps…", systemImage: "photo.stack") }
                .disabled(document.model == nil || document.decoded.isEmpty)
            Button { ExportPanels.decoder(studio) } label: { Label("Export Reference Decoder…", systemImage: "chevron.left.forwardslash.chevron.right") }
            Button { ExportPanels.libraryReport(studio) } label: { Label("Export Library Report…", systemImage: "tablecells") }
                .disabled(studio.reportableDocuments.isEmpty)
                .help("An HTML report, with a CSV alongside, covering every trained material.")
            if let model = document.model {
                LabeledContent("Payload", value: ByteCountFormatter.string(fromByteCount: Int64(model.payloadBytes), countStyle: .binary))
                LabeledContent("Bits per texel", value: String(format: "%.2f (all channels)", model.bitsPerTexel))
            }
        } header: {
            Text("Export")
        } footer: {
            Text(".ntex is an open container. Block-compressed latents (.ntexbc) keep the latents in BC5 textures a shader samples directly, with a one-hidden-layer decoder. The reference decoders are Metal shaders and single-file C headers any engine can drop in, with the format specifications.")
        }
    }
}

/// Memory the training run will keep resident, shown before training starts, with a warning (and the
/// one setting that reduces it) when it would crowd the machine.
struct TrainingMemoryRow: View {
    let plan: TrainingMemoryPlan
    let sharing: Bool
    let shareMipPairs: () -> Void

    var body: some View {
        let format = { (n: Int) in ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .memory) }
        LabeledContent("Training memory") {
            Text(format(plan.totalBytes))
                .monospacedDigit()
                .foregroundStyle(plan.fits() ? Color.primary : Color.orange)
        }
        .help(plan.summary)
        .accessibilityValue(Text(plan.summary))
        if let tile = plan.tileSize {
            Text("Targets are paged in \(tile)² tiles, so only \(format(plan.targetBytes)) of them stay resident.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        if !plan.fits() {
            VStack(alignment: .leading, spacing: Spacing.xs) {
                Label("This run needs more than 60 % of this Mac's memory. Close other apps, or train a smaller size.", systemImage: "memorychip")
                    .font(.caption)
                    .foregroundStyle(.orange)
                if !sharing {
                    Button("Share Mip-Pair Grids", action: shareMipPairs)
                        .buttonStyle(.glass)
                        .controlSize(.small)
                        .help("Cuts the latent state by about a fifth.")
                }
            }
        }
    }
}

/// "Export Block-Compressed Latents" (BC5, or RGBA8 for an engine's own encoder), its progress with
/// Cancel, and the last export's size and quality.
struct BlockLatentExportRow: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        if let progress = document.blockExportProgress {
            LabeledContent {
                HStack(spacing: Spacing.s) {
                    ProgressView(value: progress)
                        .accessibilityLabel("Fitting block-compressed latents")
                        .accessibilityValue(Text(progress, format: .percent.precision(.fractionLength(0))))
                    Button("Cancel", systemImage: "xmark.circle.fill") { studio.cancelBlockExport() }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.borderless)
                        .help("Stop the export")
                }
            } label: {
                Label("Fitting latents…", systemImage: "square.grid.3x3.square")
            }
        } else {
            Menu {
                Button("BC5 Latents (Smallest)…") { ExportPanels.blockLatents(studio, document, codec: .bc5) }
                Button("RGBA8 Latents (For Your Own BC7 or ASTC Encoder)…") { ExportPanels.blockLatents(studio, document, codec: .rgba8) }
            } label: {
                Label("Export Block-Compressed Latents", systemImage: "square.grid.3x3.square")
            }
            .disabled(document.model == nil || document.target == nil)
            .help("Writes a .ntexbc: latents as hardware-sampled textures and a one-hidden-layer decoder, fitted on the CPU in a few seconds.")
            if let summary = document.blockExportSummary {
                Text(summary)
                    .font(.caption)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }
        }
    }
}

@MainActor enum ExportPanels {
    static func blockLatents(_ studio: StudioModel, _ doc: MaterialDocument, codec: LatentCodec) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(doc.name).\(BlockLatentFormat.fileExtension)"
        panel.allowedContentTypes = [UTType(filenameExtension: BlockLatentFormat.fileExtension) ?? .data]
        panel.message = codec == .bc5 ? "BC5 latent textures with a one-hidden-layer decoder" : "RGBA8 latent textures with a one-hidden-layer decoder"
        if panel.runModal() == .OK, let url = panel.url { studio.exportBlockLatents(doc, codec: codec, to: url) }
    }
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
    static func libraryReport(_ studio: StudioModel) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "Neural Texture Report.html"
        panel.allowedContentTypes = [.html]
        panel.message = "A CSV with the same name is written alongside."
        if panel.runModal() == .OK, let url = panel.url { studio.exportLibraryReport(to: url) }
    }
    static func decoder(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.canCreateDirectories = true
        panel.prompt = "Export Here"
        panel.message = "Choose a folder for the Metal shaders, C headers and format specifications"
        if panel.runModal() == .OK, let url = panel.url { studio.exportDecoder(to: url.appending(path: "NTEX Decoder")) }
    }
}
