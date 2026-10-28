import Foundation

/// The drop-in decoders shipped with the kit: a Metal shader and a single-file C header that read
/// `.ntex` payloads, plus the format specification.
public enum ReferenceDecoder {
    public static let files = ["ntex_decode.metal", "ntex_decode_simd.metal", "ntex_decoder.h", "NTEX_FORMAT.md"]

    public static func url(for file: String) -> URL? {
        Bundle.module.url(forResource: (file as NSString).deletingPathExtension, withExtension: (file as NSString).pathExtension,
                          subdirectory: "Decoder")
    }

    public static func source(_ file: String) throws -> String {
        guard let url = url(for: file) else { throw CocoaError(.fileNoSuchFile) }
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// Copies the decoder files into `folder` and returns their URLs.
    @discardableResult
    public static func export(to folder: URL) throws -> [URL] {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return try files.map { file in
            let destination = folder.appending(path: file)
            try? FileManager.default.removeItem(at: destination)
            try source(file).write(to: destination, atomically: true, encoding: .utf8)
            return destination
        }
    }
}
