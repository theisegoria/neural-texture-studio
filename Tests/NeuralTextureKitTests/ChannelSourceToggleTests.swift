import Foundation
@testable import NeuralTextureKit
import Testing

/// The per-component ("Packed map") toggle, including packed maps that name detection missed.
@Suite struct ChannelSourceToggleTests {
    private let url = URL(fileURLWithPath: "/materials/Rock_Mystery.png")

    @Test func scalarRoleOffersTheToggleAndMovesToRed() {
        var sources = [ChannelSource(url: url, role: .ambientOcclusion)]
        #expect(sources[0].canSplitComponents, "a scalar whole-map role may be a missed packed map")
        ChannelSource.setPerComponent(true, source: url, in: &sources)
        #expect(sources[0].role == nil)
        #expect(sources[0].components?[0].role == .ambientOcclusion)
        // G and B are now free: assign them without clearing the map first.
        ChannelSource.assign(.roughness, to: url, component: 1, in: &sources)
        ChannelSource.assign(.metallic, to: url, component: 2, in: &sources)
        #expect(sources[0].roles == [.ambientOcclusion, .roughness, .metallic])
        #expect(ChannelSource.problem(in: sources) == nil)
    }

    @Test func colourRoleWithoutAlphaHidesTheToggle() {
        let source = ChannelSource(url: url, role: .albedo)
        #expect(!source.canSplitComponents)
        #expect(ChannelSource(url: url, role: .albedo, hasAlpha: true).canSplitComponents)
        #expect(ChannelSource(url: url, role: nil).canSplitComponents)
    }

    @Test func turningOffRestoresALoneRedRole() {
        var sources = [ChannelSource(url: url, role: .roughness)]
        ChannelSource.setPerComponent(true, source: url, in: &sources)
        ChannelSource.setPerComponent(false, source: url, in: &sources)
        #expect(sources[0].role == .roughness)
        #expect(sources[0].components == nil)
    }

    @Test func turningOffDropsSeveralComponentRoles() {
        var sources = [ChannelSource(url: url, role: nil)]
        ChannelSource.setPerComponent(true, source: url, in: &sources)
        ChannelSource.assign(.ambientOcclusion, to: url, component: 0, in: &sources)
        ChannelSource.assign(.roughness, to: url, component: 1, in: &sources)
        ChannelSource.setPerComponent(false, source: url, in: &sources)
        #expect(sources[0].role == nil)
        #expect(sources[0].roles.isEmpty)
    }

    @Test func colourRoleWithAlphaKeepsItsRole() {
        var sources = [ChannelSource(url: url, role: .albedo, hasAlpha: true)]
        ChannelSource.setPerComponent(true, source: url, in: &sources)
        #expect(sources[0].role == .albedo)
        ChannelSource.assign(.opacity, to: url, component: 3, in: &sources)
        #expect(sources[0].roles == [.albedo, .opacity])
    }
}
