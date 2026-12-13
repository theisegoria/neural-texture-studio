import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
@testable import NeuralTextureKit

/// A `.pbrmaterial` bundle (Material Lab's export) is imported by its manifest, not by file names.
@Suite struct MaterialBundleImportTests {
    private func writePNG(_ url: URL, gray: UInt8 = 128) throws {
        let w = 8, h = 8
        var pixels = [UInt8](repeating: gray, count: w * h * 4)
        for i in stride(from: 3, to: pixels.count, by: 4) { pixels[i] = 255 }
        let ctx = CGContext(data: &pixels, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        let image = ctx.makeImage()!
        let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, image, nil)
        #expect(CGImageDestinationFinalize(dest))
    }

    private func makeBundle(yDown: Bool, includeMetallic: Bool = false) throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("brick-\(UUID().uuidString).pbrmaterial")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var maps: [String: Any] = [:]
        for key in ["albedo", "normal", "roughness", "ao", "height", "bent_normal", "cavity", "orm", "convexity", "edge", "slope"] {
            try writePNG(folder.appendingPathComponent("\(key).png"))
            maps[key] = ["file": "\(key).png"]
        }
        if includeMetallic { try writePNG(folder.appendingPathComponent("metal.png")); maps["metallic"] = "metal.png" }
        let manifest: [String: Any] = ["maps": maps, "recipe": ["normal_y_down": yDown]]
        try JSONSerialization.data(withJSONObject: manifest).write(to: folder.appendingPathComponent("manifest.json"))
        return folder
    }

    @Test func rolesComeFromTheManifest() throws {
        let folder = try makeBundle(yDown: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let sources = try ChannelDetection.scan(folder: folder)
        let byName = Dictionary(uniqueKeysWithValues: sources.map { ($0.url.lastPathComponent, $0) })
        #expect(byName["albedo.png"]?.role == .albedo)
        #expect(byName["normal.png"]?.role == .normal)
        #expect(byName["normal.png"]?.flipGreen == false)
        #expect(byName["roughness.png"]?.role == .roughness)
        #expect(byName["ao.png"]?.role == .ambientOcclusion)
        #expect(byName["height.png"]?.role == .height)
        #expect(byName["bent_normal.png"]?.role == .bentNormal)
        #expect(byName["cavity.png"]?.role == .cavity)
        // The packed ORM gives metalness only: its AO and roughness channels repeat the separate maps.
        let orm = try #require(byName["orm.png"])
        #expect(orm.role == nil)
        #expect(orm.claims.map(\.role) == [.metallic])
        // Maps without a role here are not offered at all.
        #expect(byName["convexity.png"] == nil && byName["edge.png"] == nil && byName["slope.png"] == nil)
        // No role is claimed twice.
        let claimed = sources.flatMap { $0.claims.map(\.role) }
        #expect(Set(claimed).count == claimed.count)
    }

    @Test func yDownNormalsAreFlipped() throws {
        let folder = try makeBundle(yDown: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let normal = try #require(try ChannelDetection.scan(folder: folder).first { $0.role == .normal })
        #expect(normal.flipGreen)
        let bent = try #require(try ChannelDetection.scan(folder: folder).first { $0.role == .bentNormal })
        #expect(bent.flipGreen)
    }

    @Test func yUpNormalsAreNotFlipped() throws {
        let folder = try makeBundle(yDown: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let sources = try ChannelDetection.scan(folder: folder)
        #expect(sources.contains { $0.role == .bentNormal })
        #expect(!sources.contains { $0.flipGreen })
    }

    @Test func aSeparateMetallicMapWinsOverTheORM() throws {
        let folder = try makeBundle(yDown: false, includeMetallic: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let sources = try ChannelDetection.scan(folder: folder)
        #expect(sources.contains { $0.url.lastPathComponent == "metal.png" && $0.role == .metallic })
        #expect(!sources.contains { $0.url.lastPathComponent == "orm.png" })
    }

    @Test func aFolderWithoutAManifestFallsBackToFileNames() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("plain-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try writePNG(folder.appendingPathComponent("Rock_BaseColor.png"))
        #expect(try ChannelDetection.materialBundleSources(folder: folder) == nil)
        #expect(try ChannelDetection.scan(folder: folder).first?.role == .albedo)
    }
}
