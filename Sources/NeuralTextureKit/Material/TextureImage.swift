import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A decoded texture: `channels` float planes of `width * height` values in [0, 1] (HDR sources are
/// clamped), row 0 at the top. 8-bit, 16-bit and float sources all land here at full precision.
public struct TextureImage: Sendable {
    public var width: Int
    public var height: Int
    /// Interleaved RGBA, `width * height * 4` floats.
    public var rgba: [Float]
    /// Bits per component of the source file (8, 16 or 32).
    public var sourceBitDepth: Int

    public init(width: Int, height: Int, rgba: [Float], sourceBitDepth: Int = 32) {
        precondition(rgba.count == width * height * 4)
        self.width = width; self.height = height; self.rgba = rgba; self.sourceBitDepth = sourceBitDepth
    }

    public enum LoadError: LocalizedError {
        case unreadable(URL), undecodable(URL)
        public var errorDescription: String? {
            switch self {
            case .unreadable(let url): "Cannot open \(url.lastPathComponent)."
            case .undecodable(let url): "\(url.lastPathComponent) is not an image ImageIO can decode."
            }
        }
    }

    /// Loads PNG, TIFF, EXR, JPEG and anything else ImageIO reads. Colour values are taken as stored
    /// (no colour management), which is what texture data needs.
    public static func load(_ url: URL) throws -> TextureImage {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary) else {
            throw LoadError.unreadable(url)
        }
        guard let image = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldAllowFloat: true] as CFDictionary) else {
            throw LoadError.undecodable(url)
        }
        return try decode(image, url: url)
    }

    static func decode(_ image: CGImage, url: URL) throws -> TextureImage {
        let w = image.width, h = image.height
        let depth = image.bitsPerComponent
        if let gray = image.colorSpace, gray.model == .monochrome {
            // Grey maps: draw into a grey float context in the image's own space (no conversion).
            var plane = [Float](repeating: 0, count: w * h)
            let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
            let drawn: Bool = plane.withUnsafeMutableBytes { buffer in
                guard let ctx = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 32, bytesPerRow: w * 4,
                                          space: gray, bitmapInfo: info.rawValue) else { return false }
                ctx.interpolationQuality = .none
                ctx.setBlendMode(.copy)
                ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
                return true
            }
            guard drawn else { throw LoadError.undecodable(url) }
            var rgba = [Float](repeating: 1, count: w * h * 4)
            for i in 0..<w * h { let v = min(max(plane[i], 0), 1); rgba[i * 4] = v; rgba[i * 4 + 1] = v; rgba[i * 4 + 2] = v }
            return TextureImage(width: w, height: h, rgba: rgba, sourceBitDepth: depth)
        }
        // Draw into a float RGBA context with the image's own colour space so values are not converted.
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.genericRGBLinear)!
        var rgba = [Float](repeating: 0, count: w * h * 4)
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        let drawn: Bool = rgba.withUnsafeMutableBytes { buffer in
            guard let ctx = CGContext(data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 32, bytesPerRow: w * 16,
                                      space: space, bitmapInfo: info.rawValue) else { return false }
            ctx.interpolationQuality = .none
            ctx.setBlendMode(.copy)
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn else { throw LoadError.undecodable(url) }
        // Un-premultiply (texture alpha is data, not coverage) and clamp.
        for i in stride(from: 0, to: rgba.count, by: 4) {
            let a = rgba[i + 3]
            if a > 0, a < 1 { for c in 0..<3 { rgba[i + c] /= a } }
            for c in 0..<4 { rgba[i + c] = min(max(rgba[i + c], 0), 1) }
        }
        return TextureImage(width: w, height: h, rgba: rgba, sourceBitDepth: depth)
    }

    /// Bilinear resample to `size` x `size` (box-filtered first when shrinking by 2x or more).
    public func resampled(to size: Int) -> TextureImage {
        if width == size && height == size { return self }
        var current = self
        while current.width >= size * 2 && current.height >= size * 2 { current = current.halved() }
        if current.width == size && current.height == size { return current }
        var out = [Float](repeating: 0, count: size * size * 4)
        let sx = Float(current.width) / Float(size), sy = Float(current.height) / Float(size)
        for y in 0..<size {
            let fy = max(0, (Float(y) + 0.5) * sy - 0.5)
            let y0 = min(Int(fy), current.height - 1), y1 = min(y0 + 1, current.height - 1), ty = fy - Float(y0)
            for x in 0..<size {
                let fx = max(0, (Float(x) + 0.5) * sx - 0.5)
                let x0 = min(Int(fx), current.width - 1), x1 = min(x0 + 1, current.width - 1), tx = fx - Float(x0)
                for c in 0..<4 {
                    let a = current.rgba[(y0 * current.width + x0) * 4 + c], b = current.rgba[(y0 * current.width + x1) * 4 + c]
                    let d = current.rgba[(y1 * current.width + x0) * 4 + c], e = current.rgba[(y1 * current.width + x1) * 4 + c]
                    out[(y * size + x) * 4 + c] = (a + (b - a) * tx) + ((d + (e - d) * tx) - (a + (b - a) * tx)) * ty
                }
            }
        }
        return TextureImage(width: size, height: size, rgba: out, sourceBitDepth: sourceBitDepth)
    }

    func halved() -> TextureImage {
        let w = width / 2, h = height / 2
        var out = [Float](repeating: 0, count: w * h * 4)
        for y in 0..<h { for x in 0..<w { for c in 0..<4 {
            let i = (2 * y * width + 2 * x) * 4 + c
            out[(y * w + x) * 4 + c] = 0.25 * (rgba[i] + rgba[i + 4] + rgba[i + width * 4] + rgba[i + width * 4 + 4])
        } } }
        return TextureImage(width: w, height: h, rgba: out, sourceBitDepth: sourceBitDepth)
    }

    /// Writes an 8-bit or 16-bit PNG (values as stored, untagged sRGB space so viewers do not shift them).
    public func writePNG(to url: URL, bitDepth: Int = 8, channels: Int = 4) throws {
        try Self.writePNG(rgba: rgba, width: width, height: height, to: url, bitDepth: bitDepth, channels: channels)
    }

    public static func writePNG(rgba: [Float], width: Int, height: Int, to url: URL, bitDepth: Int = 8, channels: Int = 4) throws {
        guard let image = makeCGImage(rgba: rgba, width: width, height: height, bitDepth: bitDepth, channels: channels),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
    }

    /// An untagged-in-effect sRGB CGImage of the interleaved RGBA floats (1 = grey from R, 3 = RGB, 4 = RGBA).
    public static func makeCGImage(rgba: [Float], width: Int, height: Int, bitDepth: Int = 8, channels: Int = 4) -> CGImage? {
        let pixels = width * height
        let gray = channels == 1
        let comps = gray ? 1 : (channels == 4 ? 4 : 4)
        let space = gray ? CGColorSpace(name: CGColorSpace.linearGray)! : CGColorSpace(name: CGColorSpace.sRGB)!
        let alpha: CGImageAlphaInfo = gray ? .none : (channels == 4 ? .last : .noneSkipLast)
        let data: Data
        if bitDepth == 16 {
            var words = [UInt16](repeating: 0, count: pixels * comps)
            for i in 0..<pixels { for c in 0..<comps {
                words[i * comps + c] = UInt16(clamping: Int((min(max(rgba[i * 4 + c], 0), 1) * 65535).rounded())).bigEndian
            } }
            data = words.withUnsafeBufferPointer { Data(buffer: $0) }
        } else {
            var bytes = [UInt8](repeating: 0, count: pixels * comps)
            for i in 0..<pixels { for c in 0..<comps {
                bytes[i * comps + c] = UInt8(clamping: Int((min(max(rgba[i * 4 + c], 0), 1) * 255).rounded()))
            } }
            data = Data(bytes)
        }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        let order: CGBitmapInfo = bitDepth == 16 ? .byteOrder16Big : []
        return CGImage(width: width, height: height, bitsPerComponent: bitDepth, bitsPerPixel: bitDepth * comps,
                       bytesPerRow: width * comps * bitDepth / 8, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue | order.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
