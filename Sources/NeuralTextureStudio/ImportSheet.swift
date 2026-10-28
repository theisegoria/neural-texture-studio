import AppKit
import NeuralTextureKit
import SwiftUI
import UniformTypeIdentifiers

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
                Section {
                    ForEach(pending.sources) { source in
                        SourceRolesEditor(
                            source: source,
                            assign: { role, component in ChannelSource.assign(role, to: source.url, component: component, in: &pending.sources) },
                            setInvert: { invert, component in ChannelSource.setInvert(invert, source: source.url, component: component, in: &pending.sources) },
                            setFlipGreen: { flip in
                                if let i = pending.sources.firstIndex(where: { $0.url == source.url }) { pending.sources[i].flipGreen = flip }
                            },
                            setPerComponent: { on in
                                guard let i = pending.sources.firstIndex(where: { $0.url == source.url }) else { return }
                                pending.sources[i].components = on ? (pending.sources[i].components ?? Array(repeating: .unused, count: 4)) : nil
                            })
                    }
                } header: {
                    Text("Channels guessed from file names")
                } footer: {
                    Text("Packed maps (ORM, ARM, RMA, MRA, Metallic Smoothness, Mask Map) get one role per channel; smoothness is inverted to roughness. A base colour's alpha becomes opacity when there is no opacity map.")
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
        ChannelSource.problem(in: pending.sources)?.errorDescription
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
