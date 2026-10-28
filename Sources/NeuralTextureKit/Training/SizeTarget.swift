import Foundation

/// One trainable model configuration and the exact number of payload bytes it produces.
public struct SizeConfiguration: Sendable, Hashable, Codable, CustomStringConvertible {
    public var density: LatentDensity
    public var hiddenWidth: Int
    /// Exactly `NeuralTextureModel.payloadBytes` of a model trained with this configuration.
    public var bytes: Int

    public var description: String {
        "\(density.title) (\(density.divisors.a)/\(density.divisors.b)), hidden \(hiddenWidth): \(bytes) bytes"
    }

    /// Applies the configuration to training settings, keeping everything else.
    public func apply(to settings: inout TrainingSettings) {
        settings.density = density
        settings.hiddenWidth = hiddenWidth
    }
}

/// Size-target mode: picks the latent density and hidden width that fit a byte budget.
///
/// The trainer accepts the three `LatentDensity` presets (2/4, 4/8, 8/16) and hidden widths 32 and 64, so the
/// search space is those six configurations. Their sizes are computed exactly, mirroring
/// `NeuralTextureModel.payloadBytes`: per grid `cells² × 8` U8 codes plus 64 bytes of scale/offset, and the
/// 25 → h → h → outputs network as half weights and float biases.
public enum SizeTarget {
    public static let hiddenWidths = [32, 64]

    /// Exact payload bytes for a model of `size` × `size` with `outputs` channels.
    public static func payloadBytes(size: Int, outputs: Int, divisors a: Int, _ b: Int, hiddenWidth h: Int) -> Int {
        precondition(a >= 1 && b >= 1, "divisors must be positive")
        var bytes = 0
        for mip in 0..<NeuralTextureModel.mipCount(forSize: size) {
            for divisor in [a, b] {
                let cells = NeuralTextureModel.cells(size: size, mip: mip, divisor: divisor)
                bytes += cells * cells * NeuralTextureModel.latentChannels + 2 * NeuralTextureModel.latentChannels * 4
            }
        }
        let shape = NetworkShape(features: NeuralTextureModel.featureCount, hidden: h, outputs: outputs)
        for layer in shape.layers { bytes += layer.inputs * layer.outputs * 2 + layer.outputs * 4 }
        return bytes
    }

    public static func payloadBytes(size: Int, layout: ChannelLayout, density: LatentDensity, hiddenWidth: Int) -> Int {
        let d = density.divisors
        return payloadBytes(size: size, outputs: layout.outputs, divisors: d.a, d.b, hiddenWidth: hiddenWidth)
    }

    /// Every configuration the trainer accepts, smallest first (ties: narrower network first).
    public static func configurations(size: Int, layout: ChannelLayout) -> [SizeConfiguration] {
        var result: [SizeConfiguration] = []
        for density in LatentDensity.allCases {
            for h in hiddenWidths {
                result.append(SizeConfiguration(density: density, hiddenWidth: h,
                                                bytes: payloadBytes(size: size, layout: layout, density: density, hiddenWidth: h)))
            }
        }
        return result.sorted { ($0.bytes, $0.hiddenWidth) < ($1.bytes, $1.hiddenWidth) }
    }

    /// The highest-capacity (largest) configuration whose payload is at most `budget` bytes, or nil when even
    /// the smallest does not fit. Monotone: a larger budget never picks a smaller model.
    public static func best(size: Int, layout: ChannelLayout, budget: Int) -> SizeConfiguration? {
        configurations(size: size, layout: layout).last { $0.bytes <= budget }
    }

    /// Parses a byte count: `524288`, `512K`, `2M`, `1.5MB`, `1G`, `300KiB` (binary multiples).
    public static func parseBytes(_ text: String) -> Int? {
        var s = text.trimmingCharacters(in: .whitespaces).uppercased()
        for suffix in ["IB", "B"] where s.hasSuffix(suffix) && s.count > suffix.count { s.removeLast(suffix.count); break }
        var multiplier = 1.0
        if let last = s.last, let m = ["K": 1024.0, "M": 1_048_576.0, "G": 1_073_741_824.0][String(last)] {
            multiplier = m; s.removeLast()
        }
        guard let value = Double(s), value.isFinite, value > 0 else { return nil }
        return Int((value * multiplier).rounded(.down))
    }

    // MARK: Quality target

    public struct Trial: Sendable {
        public var configuration: SizeConfiguration
        /// Mean mip-0 PSNR of the quantized preview model.
        public var meanPSNR: Double
        public var seconds: Double
        public var steps: Int
    }

    public struct SearchResult: Sendable {
        /// Trials in the order they were run (smallest configuration first).
        public var trials: [Trial]
        /// The first trial that met the bound, or the best trial when none did.
        public var chosen: Trial?
        public var metTarget: Bool
    }

    /// Finds the smallest configuration whose short preview reaches `minimumPSNR` (mean mip-0 PSNR over the
    /// material's channels), training from the most compact configuration upward and stopping at the first
    /// that meets the bound. With `budget`, configurations above it are skipped.
    ///
    /// Previews are short runs, so they underestimate the quality a standard or thorough run reaches: the
    /// configuration chosen is conservative (the full run usually exceeds the bound, and a smaller
    /// configuration might also have met it). Trains on the CPU by default, so results are deterministic
    /// for a seed.
    public static func search(target: MaterialTarget, minimumPSNR: Double, budget: Int? = nil,
                              base: TrainingSettings = TrainingSettings(), length: TrainingLength = .preview,
                              backend: TrainingBackend = .cpu, steps: Int? = nil,
                              trial report: (Trial) -> TrainingControl = { _ in .proceed }) throws -> SearchResult {
        var candidates = configurations(size: target.size, layout: target.layout)
        if let budget { candidates = candidates.filter { $0.bytes <= budget } }
        var trials: [Trial] = []
        for configuration in candidates {
            var settings = TrainingSettings(density: configuration.density, quality: length, size: target.size, backend: backend)
            configuration.apply(to: &settings)
            settings.seed = base.seed
            settings.roleWeights = base.roleWeights
            if let steps { settings.steps = steps }
            let started = Date()
            let trainer = try NeuralTextureTrainer(target: target, settings: settings)
            let model = try trainer.train(reportEvery: max(1, settings.steps))
            let psnr = QualityReport.measure(model: model, against: target).meanPSNR()
            let trial = Trial(configuration: configuration, meanPSNR: psnr, seconds: Date().timeIntervalSince(started), steps: settings.steps)
            trials.append(trial)
            let control = report(trial)
            if psnr >= minimumPSNR { return SearchResult(trials: trials, chosen: trial, metTarget: true) }
            if control == .stop { break }
        }
        return SearchResult(trials: trials, chosen: trials.max { $0.meanPSNR < $1.meanPSNR }, metTarget: false)
    }
}
