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

    @Test func greyScalarMapsDoNotOfferTheToggle() {
        var grey = ChannelSource(url: url, role: .roughness)
        grey.hasDistinctChannels = false
        #expect(!grey.canSplitComponents)
        grey.hasDistinctChannels = true
        #expect(grey.canSplitComponents)
    }

    /// The scan's channel check on real files: the sample's grey maps match, a packed RGB map differs.
    @Test func distinctChannelsAreDetectedFromFiles() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "Toggle-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let n = 32
        var packed = [Float](repeating: 1, count: n * n * 4), grey = packed
        for i in 0..<n * n {
            packed[i * 4] = Float(i % n) / Float(n); packed[i * 4 + 1] = Float(i / n) / Float(n); packed[i * 4 + 2] = 0.2
            for c in 0..<3 { grey[i * 4 + c] = Float(i % n) / Float(n) }
        }
        let packedURL = folder.appending(path: "Rock_Roughness.png"), greyURL = folder.appending(path: "Rock_AO.png")
        try TextureImage.writePNG(rgba: packed, width: n, height: n, to: packedURL, bitDepth: 8, channels: 3)
        try TextureImage.writePNG(rgba: grey, width: n, height: n, to: greyURL, bitDepth: 8, channels: 3)
        #expect(TextureImage.hasDistinctColourChannels(packedURL))
        #expect(!TextureImage.hasDistinctColourChannels(greyURL))
        let sources = try ChannelDetection.scan(folder: folder)
        #expect(sources.first { $0.url.lastPathComponent == "Rock_Roughness.png" }?.canSplitComponents == true)
        #expect(sources.first { $0.url.lastPathComponent == "Rock_AO.png" }?.canSplitComponents == false)
    }
}
