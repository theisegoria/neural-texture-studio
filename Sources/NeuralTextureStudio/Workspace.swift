import Charts
import NeuralTextureKit
import SwiftUI

struct Workspace: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument
    @AppStorage("NTSTrainingPanelExpanded") private var panelExpanded = true

    var body: some View {
        @Bindable var studio = studio
        VStack(spacing: 0) {
            ZStack(alignment: .top) {
                TextureViewer(document: document)
                ViewerBar(document: document)
                    .padding(.top, 54)
            }
            TrainingPanel(document: document, expanded: $panelExpanded)
        }
        .background(StudioBackdrop())
        .navigationTitle(document.name)
        .navigationSubtitle(subtitle)
        .inspector(isPresented: $studio.showInspector) {
            InspectorView(document: document)
                .inspectorColumnWidth(min: 300, ideal: 340, max: 440)
        }
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                if studio.isTraining && studio.trainingID == document.id {
                    Button { studio.stopTraining() } label: { Label("Stop", systemImage: "stop.fill").labelStyle(.titleAndIcon) }
                        .help("Stop training and keep the model trained so far (⌘.)")
                } else {
                    Button { studio.startTraining(document) } label: { Label(trainTitle, systemImage: "brain").labelStyle(.titleAndIcon) }
                        .buttonStyle(.glassProminent)
                        .disabled(document.target == nil)
                        .help("Train a neural texture for this material (⌘R)")
                }
            }
            ToolbarItem(placement: .primaryAction) {
                Button { studio.showInspector.toggle() } label: { Label("Inspector", systemImage: "sidebar.trailing") }
            }
        }
    }

    private var trainTitle: String {
        if studio.isTraining && studio.trainingID != document.id { return "Queue" }
        return document.model == nil ? "Train" : "Retrain"
    }

    private var subtitle: String {
        guard document.size > 0 else { return document.state == .loading ? "Loading…" : "" }
        return "\(document.size) × \(document.size) · \(document.assignedRoles.count) channels"
    }
}

/// Channel, mip and view-mode controls floating over the viewer.
struct ViewerBar: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        @Bindable var studio = studio
        GlassEffectContainer(spacing: 10) {
            HStack(spacing: 10) {
                // A pop-up, not a segmented control: nine segments would fix the detail column's minimum
                // width above what the split view can give it and squeeze the sidebar and inspector.
                Picker("Channel", selection: $studio.channel) {
                    ForEach(document.assignedRoles) { role in Label(role.title, systemImage: role.symbol).tag(role) }
                }
                .labelsHidden()
                .fixedSize()
                .glassEffect(.regular, in: .capsule)
                .help("Channel (⌥⌘↑ / ⌥⌘↓)")

                Picker("Mip", selection: $studio.mip) {
                    ForEach(0..<max(1, NeuralTextureModel.mipCount(forSize: max(document.size, 16))), id: \.self) { m in
                        Text("Mip \(m) · \(max(document.size >> m, 1))").tag(m)
                    }
                }
                .labelsHidden()
                .fixedSize()
                .glassEffect(.regular, in: .capsule)

                Picker("View", selection: $studio.viewMode) {
                    ForEach(ViewMode.allCases) { mode in Label(mode.title, systemImage: mode.symbol).labelStyle(.iconOnly).tag(mode).help(mode.title) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                .glassEffect(.regular, in: .capsule)

                if studio.viewMode == .difference {
                    Picker("Gain", selection: $studio.differenceGain) {
                        ForEach([1.0, 4, 8, 16, 32], id: \.self) { Text("×\(Int($0))").tag($0) }
                    }
                    .labelsHidden()
                    .fixedSize()
                    .glassEffect(.regular, in: .capsule)
                    .help("Difference amplification")
                }
            }
            .controlSize(.large)
            .padding(.horizontal, 16)
        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: Training panel

struct TrainingPanel: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument
    @Binding var expanded: Bool
    @AppStorage("NTSPSNRChartMode") private var chartMode: PSNRChartMode = .mean

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Button { withAnimation(.smooth) { expanded.toggle() } } label: {
                    Image(systemName: "chevron.up").rotationEffect(.degrees(expanded ? 180 : 0))
                }
                .buttonStyle(.plain)
                .help(expanded ? "Collapse" : "Expand")
                Text("Training").font(.headline)
                status
                Spacer(minLength: 8)
                if let p = document.progress, document.state == .training {
                    ProgressView(value: p.fraction).frame(maxWidth: 220)
                    Text("\(Int(p.fraction * 100))%").monospacedDigit().foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 16).padding(.vertical, 10)
            if expanded {
                HStack(spacing: 14) {
                    LossChart(history: document.history)
                    PSNRChart(history: document.history, report: document.report, mode: $chartMode, selectedRole: studio.channel)
                }
                .frame(height: 170)
                .padding(.horizontal, 16).padding(.bottom, 14)
            }
        }
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
        .padding(12)
    }

    @ViewBuilder private var status: some View {
        let text: String = {
            switch document.state {
            case .loading: return "Loading the material…"
            case .ready: return "Ready · \(document.settings.steps.formatted()) steps × \(document.settings.batch.formatted()) texels"
            case .queued: return "Queued"
            case .training:
                guard let p = document.progress else { return "Starting on \(document.trainingDevice ?? "…")" }
                let eta = p.fraction > 0 ? p.elapsed / p.fraction - p.elapsed : 0
                return "Step \(p.step.formatted()) of \(p.steps.formatted()) · \(throughput(p.samplesPerSecond)) · \(Duration.seconds(eta).formatted(.units(allowed: [.minutes, .seconds], width: .narrow))) left\(p.quantizationAware ? " · quantization-aware" : "")"
            case .trained:
                if document.history.isEmpty, document.trainingSeconds == nil { return "Pre-trained model · Retrain to watch it learn" }
                if let s = document.trainingSeconds { return "Trained in \(Duration.seconds(s).formatted(.units(allowed: [.minutes, .seconds], width: .narrow))) on \(document.trainingDevice ?? "this Mac")" }
                return "Trained"
            case .failed(let why): return why
            }
        }()
        Text(text).font(.callout).foregroundStyle(.secondary).lineLimit(1).truncationMode(.tail)
    }
}

func throughput(_ perSecond: Double) -> String {
    perSecond >= 1e6 ? String(format: "%.1fM texels/s", perSecond / 1e6) : String(format: "%.0fk texels/s", perSecond / 1e3)
}

struct LossChart: View {
    let history: [TrainingSample]
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Loss (weighted MSE)").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            Chart(history) { s in
                LineMark(x: .value("Step", s.step), y: .value("Loss", max(s.loss, 1e-6)))
                    .interpolationMethod(.monotone)
                    .foregroundStyle(.tint)
            }
            .chartYScale(type: .log)
            .chartXAxis { AxisMarks(values: .automatic(desiredCount: 5)) }
            .overlay { if history.isEmpty { Text("Charts fill in while training").font(.callout).foregroundStyle(.tertiary) } }
        }
        .frame(maxWidth: .infinity)
    }
}

/// What the PSNR chart plots.
enum PSNRChartMode: String, CaseIterable, Identifiable {
    case mean, perChannel, selected
    var id: String { rawValue }
    var title: String {
        switch self {
        case .mean: "Mean"
        case .perChannel: "Per Channel"
        case .selected: "Selected Channel"
        }
    }
}

extension ChannelRole {
    /// One colour per role, shared by every per-channel chart.
    var psnrChartColor: Color {
        switch self {
        case .albedo: .orange
        case .normal: .blue
        case .roughness: .gray
        case .ambientOcclusion: .brown
        case .height: .mint
        case .metallic: .cyan
        case .emissive: .yellow
        case .bentNormal: .purple
        case .cavity: .pink
        case .opacity: .indigo
        }
    }
}

struct PSNRChart: View {
    let history: [TrainingSample]
    let report: QualityReport?
    @Binding var mode: PSNRChartMode
    let selectedRole: ChannelRole

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Picker("PSNR", selection: $mode) {
                    ForEach(PSNRChartMode.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .controlSize(.small)
                .fixedSize()
                .help("Plot the mean PSNR, every channel, or the channel shown in the viewer")
                Text(caption).font(.caption.weight(.semibold)).foregroundStyle(.secondary).lineLimit(1)
                Spacer(minLength: 4)
                if let value = headline { Text(String(format: "%.2f dB", value)).font(.caption.monospacedDigit().weight(.semibold)) }
            }
            chart
                .chartYScale(domain: .automatic(includesZero: false))
                .chartXAxis { AxisMarks(values: .automatic(desiredCount: 5)) }
                .overlay { if isEmpty { Text(emptyText).font(.callout).foregroundStyle(.tertiary) } }
        }
        .frame(maxWidth: .infinity)
    }

    private var snapshots: [TrainingSample] { history.filter { $0.psnr != nil } }
    private var roles: [ChannelRole] { Array(Set(snapshots.flatMap(\.rolePSNR.keys))).sorted() }

    private var caption: String {
        switch mode {
        case .mean: "PSNR, mip 0 (decoded snapshot)"
        case .perChannel: "PSNR per channel, mip 0"
        case .selected: "\(selectedRole.title) PSNR, mip 0"
        }
    }

    private var headline: Double? {
        switch mode {
        case .mean: snapshots.last?.psnr ?? report?.meanPSNR()
        case .perChannel: nil
        case .selected: snapshots.last?.rolePSNR[selectedRole] ?? report?.error(selectedRole)?.psnr
        }
    }

    private var isEmpty: Bool {
        switch mode {
        case .mean: snapshots.isEmpty
        case .perChannel: roles.isEmpty
        case .selected: !snapshots.contains { $0.rolePSNR[selectedRole] != nil }
        }
    }

    private var emptyText: String {
        if !snapshots.isEmpty, mode != .mean { return "No per-channel PSNR in this history" }
        return "Snapshots appear every few seconds while training"
    }

    @ViewBuilder private var chart: some View {
        switch mode {
        case .mean:
            Chart(snapshots) { s in
                LineMark(x: .value("Step", s.step), y: .value("PSNR", s.psnr ?? 0))
                    .interpolationMethod(.monotone)
                    .foregroundStyle(.green)
                PointMark(x: .value("Step", s.step), y: .value("PSNR", s.psnr ?? 0))
                    .symbolSize(14)
                    .foregroundStyle(.green)
            }
        case .perChannel:
            let roles = roles
            Chart {
                ForEach(roles) { role in
                    ForEach(snapshots.filter { $0.rolePSNR[role] != nil }) { s in
                        LineMark(x: .value("Step", s.step), y: .value("PSNR", s.rolePSNR[role] ?? 0), series: .value("Channel", role.title))
                            .interpolationMethod(.monotone)
                            .foregroundStyle(by: .value("Channel", role.title))
                    }
                }
            }
            .chartForegroundStyleScale(domain: roles.map(\.title), range: roles.map(\.psnrChartColor))
            .chartLegend(position: .bottom, spacing: 4)
        case .selected:
            let points = snapshots.filter { $0.rolePSNR[selectedRole] != nil }
            let color = selectedRole.psnrChartColor
            Chart(points) { s in
                LineMark(x: .value("Step", s.step), y: .value("PSNR", s.rolePSNR[selectedRole] ?? 0))
                    .interpolationMethod(.monotone)
                    .foregroundStyle(color)
                PointMark(x: .value("Step", s.step), y: .value("PSNR", s.rolePSNR[selectedRole] ?? 0))
                    .symbolSize(14)
                    .foregroundStyle(color)
            }
        }
    }
}
