import AppKit
import NeuralTextureKit
import SwiftUI

/// The material library: open materials, the bundled sample, and the import and batch actions.
struct Sidebar: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        List(selection: Binding(get: { studio.selection }, set: { studio.select($0) })) {
            if !studio.documents.isEmpty {
                Section("Materials") {
                    ForEach(studio.documents) { doc in
                        MaterialRow(document: doc)
                            .tag(doc.id)
                            .contextMenu {
                                Button("Train") { studio.startTraining(doc) }.disabled(doc.target == nil)
                                Button("Close", role: .destructive) { studio.close(doc.id) }
                            }
                    }
                }
            }
            Section("Samples") {
                SampleRow(title: DemoMaterial.name, detail: "Nine PBR channels · 512 × 512", symbol: "square.grid.3x3.fill") { studio.addDemo() }
            }
        }
        .safeAreaInset(edge: .bottom) {
            GlassEffectContainer(spacing: Spacing.s) {
                VStack(spacing: Spacing.s) {
                    if studio.documents.count > 1 || !studio.queue.isEmpty {
                        Button { studio.trainAll() } label: {
                            Label(studio.queue.isEmpty ? "Train All Untrained" : "\(studio.queue.count) Queued", systemImage: "list.bullet.rectangle")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.glass)
                        .disabled(!studio.documents.contains { $0.model == nil && $0.target != nil })
                    }
                    HStack(spacing: Spacing.s) {
                        Button { OpenPanels.importFolder(studio) } label: {
                            Label("Import Material", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.glassProminent)
                        Button { OpenPanels.openModel(studio) } label: { Image(systemName: "doc") }
                            .buttonStyle(.glass)
                            .help("Open a .ntex neural texture")
                            .accessibilityLabel("Open Neural Texture")
                    }
                }
                .controlSize(.large)
            }
            .padding(Spacing.m)
        }
    }
}

struct MaterialRow: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        HStack(spacing: 10) {
            ZStack {
                switch document.state {
                case .training:
                    ProgressView(value: document.progress?.fraction ?? 0).progressViewStyle(.circular).controlSize(.small)
                case .loading:
                    ProgressView().controlSize(.small)
                default:
                    Image(systemName: symbol).font(.title3).foregroundStyle(document.model == nil ? AnyShapeStyle(.secondary) : AnyShapeStyle(.tint))
                }
            }
            .frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(document.name).font(.headline).lineLimit(1)
                Text(detail).font(.caption).monospacedDigit().foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .padding(.vertical, 3)
        .accessibilityElement(children: .combine)
    }

    private var symbol: String {
        if document.sourcesMissing { return "questionmark.folder" }
        return switch document.state {
        case .queued: "clock"
        case .failed: "exclamationmark.triangle"
        default: document.model == nil ? "square.grid.3x3" : "square.grid.3x3.fill"
        }
    }

    private var detail: String {
        let size = document.size > 0 ? "\(document.size)² · " : ""
        if document.sourcesMissing {
            if let r = document.report { return String(format: "sources missing · %.1f dB", r.meanPSNR()) }
            return "sources missing"
        }
        switch document.state {
        case .loading: return "loading"
        case .ready: return size + "\(document.assignedRoles.count) channels · untrained"
        case .queued: return size + "queued"
        case .training: return size + "training \(Int((document.progress?.fraction ?? 0) * 100))%"
        case .trained:
            if let r = document.report { return size + String(format: "%.1f dB", r.meanPSNR()) }
            return size + "trained"
        case .failed: return "failed"
        }
    }
}

struct SampleRow: View {
    let title: String, detail: String, symbol: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: symbol).font(.title3).foregroundStyle(.secondary).frame(width: 28)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).lineLimit(1)
                    Text(detail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .padding(.vertical, 2)
    }
}
