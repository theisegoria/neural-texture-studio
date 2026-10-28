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
