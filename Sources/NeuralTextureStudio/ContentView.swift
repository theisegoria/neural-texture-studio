import AppKit
import NeuralTextureKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(StudioModel.self) private var studio
    @State private var dropTargeted = false

    var body: some View {
        @Bindable var studio = studio
        NavigationSplitView {
            Sidebar()
                .navigationSplitViewColumnWidth(min: 230, ideal: 270, max: 340)
        } detail: {
            if let doc = studio.current { Workspace(document: doc).id(doc.id) } else { WelcomeView() }
        }
        .sheet(item: $studio.pendingImport) { pending in ImportSheet(pending: pending) }
        .alert("Neural Texture Studio", isPresented: Binding(get: { studio.errorMessage != nil }, set: { if !$0 { studio.errorMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(studio.errorMessage ?? "") }
        .dropDestination(for: URL.self) { urls, _ in
            urls.forEach(studio.open)
            return !urls.isEmpty
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [10, 7]))
                    .padding(10)
                    .allowsHitTesting(false)
            }
        }
        .onOpenURL { studio.open($0) }
        .task { LaunchOptions.apply(to: studio) }
    }
}

/// Scriptable launch for demos, screenshots and UI tests, for example
///   open "Neural Texture Studio.app" --args -NTSDemoOnLaunch YES -NTSTrainOnLaunch YES
enum LaunchOptions {
    @MainActor static func apply(to studio: StudioModel) {
        let d = UserDefaults.standard
        switch d.string(forKey: "NTSAppearance") {
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        default: break
        }
        guard studio.documents.isEmpty else { return }
        if d.bool(forKey: "NTSDemoOnLaunch") { studio.addDemo() }
        if let folder = d.string(forKey: "NTSOpenFolder") {
            let url = URL(filePath: (folder as NSString).expandingTildeInPath)
            if let sources = try? ChannelDetection.scan(folder: url) {
                studio.finishImport(.init(folder: url, sources: sources), name: url.lastPathComponent)
            }
        }
        if let mode = d.string(forKey: "NTSViewMode").flatMap(ViewMode.init(rawValue:)) { studio.viewMode = mode }
        if let role = d.string(forKey: "NTSChannel").flatMap(ChannelRole.init(rawValue:)) { studio.channel = role }
        if d.object(forKey: "NTSInspector") != nil { studio.showInspector = d.bool(forKey: "NTSInspector") }
        guard let doc = studio.current else { return }
        if let length = d.string(forKey: "NTSLength").flatMap(TrainingLength.init(rawValue:)) { studio.setLength(doc, length) }
        if d.bool(forKey: "NTSTrainOnLaunch") {
            // Wait for the sources to load, then train from scratch.
            Task { @MainActor in
                while doc.target == nil, doc.state == .loading || doc.state == .trained { try? await Task.sleep(for: .milliseconds(100)) }
                if let backend = d.string(forKey: "NTSBackend").flatMap(TrainingBackend.init(rawValue:)) { studio.setBackend(doc, backend) }
                if let length = d.string(forKey: "NTSLength").flatMap(TrainingLength.init(rawValue:)) { studio.setLength(doc, length) }
                if d.object(forKey: "NTSSteps") != nil { doc.settings.steps = d.integer(forKey: "NTSSteps") }
                doc.model = nil
                studio.startTraining(doc)
            }
        }
    }
}

// MARK: Sidebar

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
            GlassEffectContainer(spacing: 8) {
                VStack(spacing: 8) {
                    if studio.documents.count > 1 || !studio.queue.isEmpty {
                        Button { studio.trainAll() } label: {
                            Label(studio.queue.isEmpty ? "Train All Untrained" : "\(studio.queue.count) Queued", systemImage: "list.bullet.rectangle")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.glass)
                        .disabled(!studio.documents.contains { $0.model == nil && $0.target != nil })
                    }
                    HStack(spacing: 8) {
                        Button { OpenPanels.importFolder(studio) } label: {
                            Label("Import Material", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.glassProminent)
                        Button { OpenPanels.openModel(studio) } label: { Image(systemName: "doc") }
                            .buttonStyle(.glass)
                            .help("Open a .ntex neural texture")
                    }
                }
                .controlSize(.large)
            }
            .padding(12)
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
                Text(detail).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .padding(.vertical, 3)
    }

    private var symbol: String {
        switch document.state {
        case .queued: "clock"
        case .failed: "exclamationmark.triangle"
        default: document.model == nil ? "square.grid.3x3" : "square.grid.3x3.fill"
        }
    }

    private var detail: String {
        let size = document.size > 0 ? "\(document.size)² · " : ""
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

// MARK: Welcome

struct WelcomeView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        ZStack {
            StudioBackdrop()
            ScrollView {
                VStack(spacing: 30) {
                    VStack(spacing: 12) {
                        Image(nsImage: NSApp.applicationIconImage)
                            .resizable().frame(width: 112, height: 112)
                            .shadow(color: .black.opacity(0.35), radius: 18, y: 10)
                        Text("Neural Texture Studio")
                            .font(.system(size: 38, weight: .bold))
                            .foregroundStyle(.white)
                        Text("Compress whole PBR material sets into one small neural texture,\ntrained on your Mac and decoded anywhere with a few lines of shader code.")
                            .font(.title3).multilineTextAlignment(.center).foregroundStyle(.white.opacity(0.72))
                    }

                    DropZone()

                    HStack(spacing: 14) {
                        Step(number: 1, title: "Import", detail: "A folder of albedo, normal, roughness, AO, height, metallic, emissive, bent normal and cavity maps.", symbol: "square.and.arrow.down")
                        Step(number: 2, title: "Train", detail: "Latent grids and a tiny shared network learn every channel and mip at once, on the GPU.", symbol: "brain")
                        Step(number: 3, title: "Ship", detail: "An open .ntex file plus a drop-in Metal shader and C decoder for your engine.", symbol: "shippingbox")
                    }
                    .frame(maxWidth: 820)

                    SampleCard(title: DemoMaterial.name, detail: "A procedural painted-metal material with all nine channels. Pre-trained, so you can compare at once, or train it yourself in about a minute.",
                               symbol: "square.grid.3x3.fill") { studio.addDemo() }
                        .frame(maxWidth: 820)
                }
                .padding(.horizontal, 40).padding(.vertical, 56)
                .frame(maxWidth: .infinity)
            }
            .scrollIndicators(.hidden)
        }
        .navigationTitle("Welcome")
    }
}

/// The deep gradient behind the viewer and the welcome screen, extended under the sidebar.
struct StudioBackdrop: View {
    var body: some View {
        RadialGradient(colors: [Color(red: 0.16, green: 0.17, blue: 0.22), Color(red: 0.04, green: 0.05, blue: 0.07)],
                       center: .init(x: 0.5, y: 0.42), startRadius: 40, endRadius: 900)
            .ignoresSafeArea()
            .backgroundExtensionEffect()
    }
}

struct DropZone: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "square.stack.3d.down.right").font(.system(size: 34, weight: .light)).foregroundStyle(.white.opacity(0.85))
            Text("Drop a material folder here").font(.title3.weight(.semibold)).foregroundStyle(.white)
            Text("PNG, TIFF or EXR maps, 8 or 16 bits · or a .ntex neural texture")
                .font(.callout).foregroundStyle(.white.opacity(0.6))
            GlassEffectContainer(spacing: 10) {
                HStack(spacing: 10) {
                    Button { OpenPanels.importFolder(studio) } label: { Label("Import Material…", systemImage: "square.and.arrow.down") }
                        .buttonStyle(.glassProminent)
                    Button { OpenPanels.openModel(studio) } label: { Label("Open Neural Texture…", systemImage: "doc") }
                        .buttonStyle(.glass)
                }
                .controlSize(.extraLarge)
            }
            .padding(.top, 4)
        }
        .padding(.vertical, 30).padding(.horizontal, 40)
        .frame(maxWidth: 820)
        .background {
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .strokeBorder(.white.opacity(0.22), style: StrokeStyle(lineWidth: 1.5, dash: [8, 6]))
        }
        .glassEffect(.clear, in: .rect(cornerRadius: 28))
    }
}

struct Step: View {
    let number: Int, title: String, detail: String, symbol: String
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Image(systemName: symbol).font(.title2).foregroundStyle(.tint)
                Spacer()
                Text("\(number)").font(.caption.weight(.bold)).foregroundStyle(.white.opacity(0.5))
            }
            Text(title).font(.headline).foregroundStyle(.white)
            Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(18)
        .frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
        .glassEffect(.regular, in: .rect(cornerRadius: 22))
    }
}

struct SampleCard: View {
    let title: String, detail: String, symbol: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: symbol).font(.system(size: 26)).foregroundStyle(.tint).frame(width: 36)
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.headline).foregroundStyle(.white)
                    Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).multilineTextAlignment(.leading)
                }
                Spacer(minLength: 0)
                Image(systemName: "arrow.right.circle.fill").font(.title2).foregroundStyle(.white.opacity(0.5))
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect(cornerRadius: 22))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityIdentifier("sample-card")
        .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 22))
    }
}

// MARK: Import

struct ImportSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    @State var pending: StudioModel.PendingImport
    @State private var name = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Import Material").font(.title2.weight(.semibold))
            TextField("Name", text: $name)
            Form {
                Section("Channels guessed from file names") {
                    ForEach($pending.sources) { $source in
                        Picker(selection: $source.role) {
                            Text("Unused").tag(ChannelRole?.none)
                            Divider()
                            ForEach(ChannelRole.allCases) { Label($0.title, systemImage: $0.symbol).tag(ChannelRole?.some($0)) }
                        } label: {
                            Text(source.url.lastPathComponent).lineLimit(1).truncationMode(.middle)
                        }
                    }
                }
            }
            .formStyle(.grouped)
            .frame(minHeight: 260)
            if let problem { Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).font(.callout) }
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Import") {
                    studio.finishImport(pending, name: name.isEmpty ? pending.folder.lastPathComponent : name)
                    dismiss()
                }
                .keyboardShortcut(.defaultAction)
                .buttonStyle(.glassProminent)
                .disabled(problem != nil)
            }
        }
        .padding(24)
        .frame(minWidth: 520, idealWidth: 560, minHeight: 440)
        .onAppear { name = pending.folder.lastPathComponent }
    }

    private var problem: String? {
        let roles = pending.sources.compactMap(\.role)
        if roles.isEmpty { return "Assign a role to at least one map." }
        if Set(roles).count != roles.count { return "Each role can be used once." }
        return nil
    }
}

@MainActor enum OpenPanels {
    static func importFolder(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = true; panel.allowsMultipleSelection = true
        panel.message = "Choose material folders (or a map inside one)"
        panel.prompt = "Import"
        if panel.runModal() == .OK { panel.urls.forEach(studio.open) }
    }
    static func openModel(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: NTEXFormat.fileExtension) ?? .data]
        panel.allowsMultipleSelection = true
        if panel.runModal() == .OK { panel.urls.forEach(studio.open) }
    }
}
