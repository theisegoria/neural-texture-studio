// swift-tools-version: 6.2
// Neural Texture Studio: random-access neural texture compression (NTC) for PBR material sets,
// trained on Apple silicon. No third-party dependencies: MetalPerformanceShadersGraph and
// Accelerate for training, ImageIO for texture I/O and block-compression baselines, SwiftUI for the app.
import PackageDescription

let package = Package(
    name: "NeuralTextureStudio",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "NeuralTextureKit", targets: ["NeuralTextureKit"]),
        .executable(name: "neural-texture", targets: ["neural-texture"]),
        .executable(name: "NeuralTextureStudio", targets: ["NeuralTextureStudio"]),
    ],
    targets: [
        .target(name: "NeuralTextureKit", resources: [.copy("Resources/Decoder"), .copy("Resources/Training")],
                swiftSettings: [.swiftLanguageMode(.v6)]),
        .executableTarget(name: "neural-texture", dependencies: ["NeuralTextureKit"], swiftSettings: [.swiftLanguageMode(.v6)]),
        .executableTarget(name: "NeuralTextureStudio", dependencies: ["NeuralTextureKit"], exclude: ["Resources"],
                          swiftSettings: [.swiftLanguageMode(.v6)]),
        // Compiles the drop-in C reference decoder so the tests can check it against the Swift decoder.
        .target(name: "CReferenceDecoder", path: "Tests/CReferenceDecoder"),
        .testTarget(name: "NeuralTextureKitTests", dependencies: ["NeuralTextureKit", "CReferenceDecoder"],
                    swiftSettings: [.swiftLanguageMode(.v6)]),
        // App-level logic and offscreen renders of the app's views (no windows are opened).
        .testTarget(name: "NeuralTextureStudioTests", dependencies: ["NeuralTextureStudio", "NeuralTextureKit"],
                    swiftSettings: [.swiftLanguageMode(.v6)]),
    ]
)
