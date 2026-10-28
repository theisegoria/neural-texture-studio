import NeuralTextureKit
import SwiftUI

struct ChannelsSection: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument

    var body: some View {
        let locked = studio.trainingID == document.id
        Section {
            if document.sources.isEmpty {
                Text("Opened from a model file; put the material's maps in a folder next to it, with the same name, to compare.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            ForEach(document.sources) { source in
                SourceRolesEditor(
                    source: source,
                    assign: { role, component in studio.assignRole(document, source: source.url, component: component, to: role) },
                    setInvert: { invert, component in studio.setComponentInvert(document, source: source.url, component: component, invert) },
                    setFlipGreen: { studio.setFlipGreen(document, source: source.url, $0) },
                    setPerComponent: { studio.setPerComponent(document, source: source.url, $0) })
                .disabled(locked)
            }
        } header: {
            Text("Channels")
        } footer: {
            if document.size > 0 {
                Text("Roles were guessed from file names; packed maps (ORM, Mask Map, ...) split into one role per channel. Maps are trained at \(document.size) × \(document.size); others are resampled to it.")
            }
        }
    }
}

/// One source's role picker plus, for packed maps or maps with alpha, per-component rows.
/// Shared by the inspector and the import sheet. Layout is flexible (no fixed widths).
struct SourceRolesEditor: View {
    let source: ChannelSource
    var assign: (ChannelRole?, Int?) -> Void
    var setInvert: (Bool, Int) -> Void
    var setFlipGreen: (Bool) -> Void
    var setPerComponent: (Bool) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker(selection: Binding(get: { source.role }, set: { assign($0, nil) })) {
                Text(source.isPacked ? "Channels only" : "Unused").tag(ChannelRole?.none)
                Divider()
                ForEach(ChannelRole.allCases) { role in Label(role.title, systemImage: role.symbol).tag(ChannelRole?.some(role)) }
            } label: {
                HStack(spacing: 6) {
                    Text(source.url.lastPathComponent).lineLimit(1).truncationMode(.middle).help(source.url.path)
                    if let packed = source.packedLayoutName {
                        Text(packed)
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 6).padding(.vertical, 2)
                            .glassEffect(.regular.tint(.accentColor.opacity(0.25)), in: .capsule)
                    }
                }
            }
            if source.role == .normal || source.role == .bentNormal {
                Toggle("DirectX normal (flip green)", isOn: Binding(get: { source.flipGreen }, set: { setFlipGreen($0) }))
                    .font(.caption)
            }
            if source.components != nil {
                ComponentRoleRows(source: source, assign: { assign($0, $1) }, setInvert: setInvert)
            }
            if canSplit {
                Toggle(source.hasAlpha && source.role != nil ? "Use alpha / channels separately" : "Packed map (one role per channel)",
                       isOn: Binding(get: { source.components != nil }, set: { setPerComponent($0) }))
                    .font(.caption)
            }
        }
    }

    /// The per-component toggle shows while editing is on, or when there is a free component to use.
    /// Offered for packed maps, maps with alpha and unassigned maps; an ordinary single-role map (a grey
    /// roughness map, say) does not show the toggle. Set the role to Unused to split a map detection missed.
    private var canSplit: Bool {
        if source.components != nil { return true }
        if source.role == nil { return true }
        return source.hasAlpha && source.role!.components < 4
    }
}

/// R, G, B, A rows: a scalar role and an invert toggle each. Components the whole-map role reads
/// are hidden; A shows only for files with alpha (or when already assigned).
struct ComponentRoleRows: View {
    let source: ChannelSource
    var assign: (ChannelRole?, Int) -> Void
    var setInvert: (Bool, Int) -> Void

    private static let scalarRoles = ChannelRole.allCases.filter { $0.components == 1 }
    private static let tints: [Color] = [.red, .green, .blue, .secondary]

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(visible, id: \.self) { k in
                let c = source.components?[k] ?? .unused
                HStack(spacing: 8) {
                    Text(ChannelSource.componentNames[k])
                        .font(.caption.monospaced().weight(.bold))
                        .foregroundStyle(Self.tints[k])
                        .accessibilityLabel("Channel \(ChannelSource.componentNames[k])")
                    Picker("Channel \(ChannelSource.componentNames[k]) role", selection: Binding(get: { c.role }, set: { assign($0, k) })) {
                        Text("Unused").tag(ChannelRole?.none)
                        Divider()
                        ForEach(Self.scalarRoles) { role in Label(role.title, systemImage: role.symbol).tag(ChannelRole?.some(role)) }
                    }
                    .labelsHidden()
                    .controlSize(.small)
                    Toggle("Invert", isOn: Binding(get: { c.invert }, set: { setInvert($0, k) }))
                        .toggleStyle(.checkbox)
                        .controlSize(.small)
                        .disabled(c.role == nil)
                        .help("Store 1 − value (smoothness or glossiness as roughness)")
                }
            }
        }
        .padding(.leading, 12)
    }

    private var visible: [Int] {
        let first = source.role?.components ?? 0
        let alphaShown = source.hasAlpha || source.components?[3].role != nil
        let last = alphaShown ? 4 : 3
        return first < last ? Array(first..<last) : []
    }
}
