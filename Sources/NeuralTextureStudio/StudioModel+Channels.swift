import Foundation
import NeuralTextureKit

/// Channel-assignment mutations, including packed maps (per-component roles, inversion).
extension StudioModel {
    /// Assigns `role` to a source as a whole (`component` nil) or to one of its components, clearing
    /// it from every other map and component so no role is claimed twice.
    func assignRole(_ doc: MaterialDocument, source: URL, component: Int? = nil, to role: ChannelRole?) {
        ChannelSource.assign(role, to: source, component: component, in: &doc.sources)
        resetAfterChannelChange(doc)
    }

    /// Stores 1 - v for one component (smoothness or glossiness packed as roughness).
    func setComponentInvert(_ doc: MaterialDocument, source: URL, component: Int, _ invert: Bool) {
        ChannelSource.setInvert(invert, source: source, component: component, in: &doc.sources)
        if doc.sources.first(where: { $0.url == source })?.components?[component].role != nil { resetAfterChannelChange(doc) }
    }

    /// Turns per-component (packed) editing on or off for a source (see `ChannelSource.setPerComponent`).
    func setPerComponent(_ doc: MaterialDocument, source: URL, _ on: Bool) {
        guard let i = doc.sources.firstIndex(where: { $0.url == source }) else { return }
        let before = doc.sources[i]
        ChannelSource.setPerComponent(on, source: source, in: &doc.sources)
        // Only a change to the claimed roles invalidates the trained model.
        func signature(_ s: ChannelSource) -> [String] { s.claims.map { "\($0.role.rawValue)@\($0.component ?? -1)" } }
        if signature(doc.sources[i]) != signature(before) {
            resetAfterChannelChange(doc)
        }
    }

    /// Mirrors StudioModel's private reset: drop the trained model and measurements, then reload.
    private func resetAfterChannelChange(_ doc: MaterialDocument) {
        doc.model = nil; doc.decoded = []; doc.report = nil; doc.baselines = [:]; doc.history = []
        doc.decodeGeneration += 1
        load(doc)
    }
}
