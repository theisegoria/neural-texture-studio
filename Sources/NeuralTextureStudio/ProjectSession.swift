import AppKit
import NeuralTextureKit
import SwiftUI
import UniformTypeIdentifiers

extension UTType {
    /// Declared in Info.plist (conforms to com.apple.package); falls back to a dynamic type for SwiftPM builds.
    static var neuralTextureProject: UTType {
        UTType(ProjectFile.typeIdentifier) ?? UTType(filenameExtension: ProjectFile.fileExtension, conformingTo: .package) ?? .package
    }
}

/// Saving and reopening `.ntexproject` sessions.
extension StudioModel {
    nonisolated static let reopenLastSessionKey = "NTSReopenLastSession"

    var projectName: String? { projectURL?.deletingPathExtension().lastPathComponent }

    /// Unsaved changes: structural edits since the last save, or settings that differ from the saved file.
    var isEdited: Bool {
        if editCount != savedEditCount { return true }
        guard let saved = savedProject else { return !documents.isEmpty }
        return saved.materials != makeProjectFile().materials
    }

    // MARK: Snapshot

    func makeProjectFile(session: ProjectFile.Session? = nil) -> ProjectFile {
        let materials = documents.map { doc in
            ProjectFile.Material(name: doc.name, folderPath: doc.folder?.path, sources: doc.sources,
                                 settings: doc.pendingSettings ?? doc.settings, length: doc.length, isDemo: doc.isDemo,
                                 trainingDevice: doc.trainingDevice, trainingSeconds: doc.trainingSeconds)
        }
        let view = ProjectFile.ViewState(viewMode: viewMode.rawValue, channel: channel, mip: mip,
                                         differenceGain: differenceGain, showInspector: showInspector)
        return ProjectFile(materials: materials, selectedMaterial: documents.firstIndex { $0.id == selection }, view: view, session: session)
    }

    func makePackage(session: ProjectFile.Session? = nil) -> ProjectPackage {
        var package = ProjectPackage(file: makeProjectFile(session: session))
        for (n, doc) in documents.enumerated() {
            // A material mid-training has no model yet; its partial history is still worth keeping.
            if let model = doc.model, doc.state != .training { package.models[n] = model }
            if !doc.history.isEmpty || doc.report != nil { package.histories[n] = ProjectHistory(samples: doc.history, report: doc.report) }
        }
        return package
    }

    // MARK: Commands

    func newProject() {
        guard confirmDiscardingChanges() else { return }
        clearSession()
        projectURL = nil
        markSaved(nil)
    }

    func openProject(_ url: URL) {
        guard confirmDiscardingChanges() else { return }
        do {
            let package = try ProjectPackage.read(from: url)
            restore(package, projectURL: url, edited: false)
            noteRecent(url)
        } catch { errorMessage = error.localizedDescription }
    }

    /// Saves to the project's file, asking for one first if the session has never been saved.
    @discardableResult func saveProject() -> Bool {
        guard let url = projectURL else { return saveProjectAs() }
        return write(to: url)
    }

    @discardableResult func saveProjectAs() -> Bool {
        let panel = NSSavePanel()
        panel.title = "Save Project"
        panel.nameFieldStringValue = "\(projectName ?? current?.name ?? "Untitled").\(ProjectFile.fileExtension)"
        panel.allowedContentTypes = [.neuralTextureProject]
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, var url = panel.url else { return false }
        if url.pathExtension.lowercased() != ProjectFile.fileExtension { url.appendPathExtension(ProjectFile.fileExtension) }
        return write(to: url)
    }

    private func write(to url: URL) -> Bool {
        do {
            let package = makePackage()
            try package.write(to: url)
            projectURL = url
            markSaved(package.file)
            noteRecent(url)
            return true
        } catch {
            errorMessage = "The project couldn’t be saved. \(error.localizedDescription)"
            return false
        }
    }

    private func markSaved(_ file: ProjectFile?) {
        savedProject = file ?? makeProjectFile()
        savedEditCount = editCount
    }

    /// Asks to save unsaved changes before the session is replaced. False cancels.
    func confirmDiscardingChanges() -> Bool {
        guard !documents.isEmpty, isEdited else { return true }
        let alert = NSAlert()
        alert.messageText = "Do you want to save the changes to \(projectName ?? "this session")?"
        alert.informativeText = "Your changes will be lost if you don’t save them."
        alert.addButton(withTitle: "Save…")
        alert.addButton(withTitle: "Cancel")
        alert.addButton(withTitle: "Don’t Save")
        switch alert.runModal() {
        case .alertFirstButtonReturn: return saveProject()
        case .alertThirdButtonReturn: return true
        default: return false
        }
    }

    private func clearSession() {
        if isTraining { stopTraining() }
        queue.removeAll()
        documents.removeAll()
        selection = nil
    }

    // MARK: Restore

    func restore(_ package: ProjectPackage, projectURL url: URL?, edited: Bool) {
        clearSession()
        let file = package.file
        for (n, m) in file.materials.enumerated() {
            var folder = m.folderPath.map { URL(filePath: $0) }
            var sources = m.sources
            if m.isDemo, let demo = StudioResources.demoFolder {
                // The bundled demo moves with the app; re-point its maps at this copy.
                folder = demo
                sources = sources.map { var s = $0; s.url = demo.appending(path: $0.url.lastPathComponent); return s }
            }
            let doc = MaterialDocument(name: m.name, folder: folder, sources: sources)
            doc.settings = m.settings
            doc.length = m.length
            doc.isDemo = m.isDemo
            doc.trainingDevice = m.trainingDevice
            doc.trainingSeconds = m.trainingSeconds
            doc.model = package.models[n]
            doc.history = package.histories[n]?.samples ?? []
            doc.report = package.histories[n]?.report
            documents.append(doc)
            let material = ProjectFile.Material(name: m.name, folderPath: folder?.path, sources: sources, settings: m.settings)
            if ProjectPackage.sourcesExist(material) {
                doc.pendingSettings = m.settings
                load(doc)
            } else {
                doc.sourcesMissing = true
                if doc.model != nil {
                    doc.state = .trained
                    decode(doc)
                } else {
                    doc.state = .failed("The source maps are missing.")
                }
            }
        }
        viewMode = ViewMode(rawValue: file.view.viewMode) ?? .sideBySide
        channel = file.view.channel
        differenceGain = file.view.differenceGain
        showInspector = file.view.showInspector
        let selected = file.selectedMaterial.flatMap { documents.indices.contains($0) ? documents[$0].id : nil }
        select(selected ?? documents.first?.id)
        // After `select`, which clamps to a still-loading material's size; `load` clamps again once sized.
        mip = file.view.mip
        projectURL = url
        markSaved(makeProjectFile())
        if edited { editCount += 1 }
    }

    // MARK: Recent projects

    func noteRecent(_ url: URL) {
        recentProjects.removeAll { $0.standardizedFileURL == url.standardizedFileURL }
        recentProjects.insert(url, at: 0)
        if recentProjects.count > 10 { recentProjects.removeLast(recentProjects.count - 10) }
        UserDefaults.standard.set(recentProjects.map(\.path), forKey: "NTSRecentProjects")
    }

    func clearRecentProjects() {
        recentProjects = []
        UserDefaults.standard.removeObject(forKey: "NTSRecentProjects")
    }

    // MARK: Session autosave

    static var lastSessionURL: URL {
        URL.applicationSupportDirectory.appending(path: "Neural Texture Studio/Last Session.\(ProjectFile.fileExtension)")
    }

    /// Called at quit: keeps the whole session, unsaved edits included, for the next launch.
    func autosaveSession() {
        let url = Self.lastSessionURL
        guard !documents.isEmpty else { try? FileManager.default.removeItem(at: url); return }
        let package = makePackage(session: .init(projectPath: projectURL?.path, edited: isEdited))
        try? package.write(to: url)
    }

    /// Reopens the autosaved session when the setting is on (default) and nothing else was opened.
    func reopenLastSessionIfWanted() {
        let defaults = UserDefaults.standard
        let wanted = defaults.object(forKey: Self.reopenLastSessionKey) == nil || defaults.bool(forKey: Self.reopenLastSessionKey)
        guard wanted, documents.isEmpty, FileManager.default.fileExists(atPath: Self.lastSessionURL.path) else { return }
        guard let package = try? ProjectPackage.read(from: Self.lastSessionURL) else { return }
        let original = package.file.session?.projectPath.map { URL(filePath: $0) }
        let originalExists = original.map { FileManager.default.fileExists(atPath: $0.path) } ?? false
        restore(package, projectURL: originalExists ? original : nil, edited: package.file.session?.edited ?? false)
    }
}

@MainActor enum ProjectPanels {
    /// Opens projects, neural textures or material folders.
    static func open(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.neuralTextureProject, UTType(filenameExtension: NTEXFormat.fileExtension) ?? .data]
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.message = "Open a project, a neural texture or a material folder"
        if panel.runModal() == .OK { panel.urls.forEach(studio.open) }
    }
}

/// Mirrors the edited state onto the window's close button and the project file onto its proxy icon.
struct WindowDocumentState: NSViewRepresentable {
    let edited: Bool
    let url: URL?

    func makeNSView(context: Context) -> NSView { NSView() }

    func updateNSView(_ view: NSView, context: Context) {
        let edited = edited, url = url
        DispatchQueue.main.async {
            guard let window = view.window else { return }
            if window.isDocumentEdited != edited { window.isDocumentEdited = edited }
            if window.representedURL != url { window.representedURL = url }
        }
    }
}

/// A zero-size observer so only it re-renders when the edited state changes.
struct ProjectEditedTracker: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        WindowDocumentState(edited: studio.isEdited, url: studio.projectURL)
            .allowsHitTesting(false)
    }
}
