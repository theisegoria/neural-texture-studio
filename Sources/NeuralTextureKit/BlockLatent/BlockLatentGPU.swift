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
