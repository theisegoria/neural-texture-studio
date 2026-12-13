import Foundation
import Metal

/// Metal resources for `ntexbc_decode.metal`: the latent textures and the NTEXBCParams constant block.
extension BlockLatentModel {
    /// The Metal pixel format of the latent textures (`bc5_rgUnorm` needs `supportsBCTextureCompression`).
    public var metalPixelFormat: MTLPixelFormat { codec == .bc5 ? .bc5_rgUnorm : .rgba8Unorm }

    /// Byte offsets of each layer's weights and biases in the encoded `.ntexbc` file.
    public var networkOffsets: (weights: [Int], biases: [Int]) {
        func pad(_ n: Int) -> Int { (n + 3) & ~3 }
        var at = pad(BlockLatentFormat.headerBytes + 4 * layout.entries.count + min(name.utf8.count, 1024))
        var weights: [Int] = [], biases: [Int] = []
        for layer in layers {
            weights.append(at); at = pad(at + 2 * layer.inputs * layer.outputs)
            biases.append(at); at += 4 * layer.outputs
        }
        return (weights, biases)
    }

    /// The NTEXBCParams constant block (2,112 bytes; the last 16 hold `mipPairs` and padding).
    public func gpuParams() -> Data {
        var w = ByteWriter()
        for v in [size, mips, hiddenWidth, outputs, codec.texturesPerGrid, codec.channelsPerTexture, aDivisor, bDivisor] { w.u32(UInt32(v)) }
        let offsets = networkOffsets
        for v in offsets.weights + offsets.biases { w.u32(UInt32(v)) }
        for table in [\Grid.scale, \Grid.offset] {
            for m in 0..<16 { for kind in 0..<2 { for c in 0..<8 { w.f32(m < mips ? grids[latentMip(m)][kind][keyPath: table][c] : 0) } } }
        }
        for v in [sharesMipPairs ? 1 : 0, 0, 0, 0] { w.u32(UInt32(v)) }
        return w.data
    }

    /// The latent textures, grid A's then grid B's, each with every trained mip as a mip level. A
    /// mip-paired model fills only the even levels (the odd ones are allocated but never sampled).
    public func makeTextures(device: MTLDevice) throws -> [MTLTexture] {
        try levels.enumerated().map { t, texture in
            let base = grids[0][t / codec.texturesPerGrid].cells
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: metalPixelFormat, width: base, height: base, mipmapped: true)
            descriptor.mipmapLevelCount = mips
            descriptor.usage = .shaderRead
            descriptor.storageMode = .shared
            guard let tex = device.makeTexture(descriptor: descriptor) else { throw CocoaError(.featureUnsupported) }
            for (j, level) in texture.enumerated() {
                let m = sharesMipPairs ? 2 * j : j
                let extent = grids[m][t / codec.texturesPerGrid].cells
                let bytesPerRow = codec == .bc5 ? ((extent + 3) / 4) * BC5Codec.blockBytes : extent * 4
                level.withUnsafeBytes { raw in
                    tex.replace(region: MTLRegionMake2D(0, 0, extent, extent), mipmapLevel: m, withBytes: raw.baseAddress!, bytesPerRow: bytesPerRow)
                }
            }
            return tex
        }
    }
}

extension BC5Codec.Interpolation {
    private static let probeSource = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void ntexbc_probe(texture2d<float, access::read> t [[texture(0)]], device float2 *out [[buffer(0)]],
                             uint2 g [[thread_position_in_grid]]) {
        if (g.x >= t.get_width() || g.y >= t.get_height()) return;
        out[g.y * t.get_width() + g.x] = t.read(g).rg;
    }
    """

    /// The rule `device`'s texture unit follows when it decodes BC5, found by reading back four probe
    /// blocks (both palette modes, every index). Returns nil when the device has no BC support or when
    /// neither known rule reproduces every probe texel.
    public static func probe(device: MTLDevice) throws -> BC5Codec.Interpolation? {
        guard device.supportsBCTextureCompression else { return nil }
        // Texel i of every block uses index i % 8. R and G carry different endpoint pairs.
        var bits: UInt64 = 0
        for i in 0..<16 { bits |= UInt64(i % 8) << (3 * UInt64(i)) }
        let indices = (0..<6).map { UInt8(truncatingIfNeeded: bits >> (8 * UInt64($0))) }
        let pairs: [(Int, Int)] = [(203, 55), (0, 1), (255, 0), (17, 240), (128, 127), (3, 250), (91, 12), (40, 41)]
        var bytes: [UInt8] = []
        for p in pairs { bytes += [UInt8(p.0), UInt8(p.1)] + indices }
        let width = 16, height = 4
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bc5_rgUnorm, width: width, height: height, mipmapped: false)
        descriptor.usage = .shaderRead; descriptor.storageMode = .shared
        let library = try device.makeLibrary(source: probeSource, options: nil)
        guard let function = library.makeFunction(name: "ntexbc_probe"), let texture = device.makeTexture(descriptor: descriptor),
              let queue = device.makeCommandQueue(), let commands = queue.makeCommandBuffer(),
              let encoder = commands.makeComputeCommandEncoder(),
              let out = device.makeBuffer(length: width * height * 8, options: .storageModeShared) else { throw CocoaError(.featureUnsupported) }
        let pipeline = try device.makeComputePipelineState(function: function)
        bytes.withUnsafeBytes { texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: (width / 4) * BC5Codec.blockBytes) }
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0); encoder.setBuffer(out, offset: 0, index: 0)
        encoder.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 4, depth: 1))
        encoder.endEncoding(); commands.commit(); commands.waitUntilCompleted()
        let gpu = UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: SIMD2<Float>.self), count: width * height)
        return BC5Codec.Interpolation.allCases.first { rule in
            (0..<height).allSatisfy { y in (0..<width).allSatisfy { x in (0..<2).allSatisfy { c in
                let (r0, r1) = pairs[(x / 4) * 2 + c]
                return abs(gpu[y * width + x][c] - BC5Codec.paletteValue(r0, r1, (y * 4 + x % 4) % 8, interpolation: rule)) <= 1e-6
            } } }
        }
    }
}
