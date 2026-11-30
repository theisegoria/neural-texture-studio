import AppKit
import SwiftUI

/// Spacing on an 8 pt grid (with a 4 pt half step for tight rows).
enum Spacing {
    static let xxs: CGFloat = 2
    static let xs: CGFloat = 4
    static let s: CGFloat = 8
    static let m: CGFloat = 16
    static let l: CGFloat = 24
    static let xl: CGFloat = 32
    static let xxl: CGFloat = 48
}

/// Corner radii.
enum Radius {
    static let small: CGFloat = 6
    static let medium: CGFloat = 10
    static let large: CGFloat = 16
    static let card: CGFloat = 20
}

/// The app's colours: one accent (glassy teal) plus semantic system colours. Charts draw their series
/// from `chart`, in order, so every chart in the app uses the same palette.
enum Palette {
    /// Glassy teal, deeper in light mode for contrast on white, brighter in dark mode.
    static let accent = Color(nsColor: NSColor(name: "NTSAccent") { appearance in
        appearance.bestMatch(from: [.darkAqua, .vibrantDark]) != nil
            ? NSColor(srgbRed: 0.27, green: 0.80, blue: 0.78, alpha: 1)
            : NSColor(srgbRed: 0.03, green: 0.52, blue: 0.53, alpha: 1)
    })
    /// Series colours for charts (teal first, then hues spaced for colour-blind separation).
    static let chart: [Color] = [accent, .orange, .indigo, .pink, .green, .yellow, .cyan, .brown, .purple, .mint]
    /// The canvas behind texture previews, dark in both appearances so maps read at their true values.
    static let canvasTop = Color(red: 0.16, green: 0.17, blue: 0.22)
    static let canvasBottom = Color(red: 0.04, green: 0.05, blue: 0.07)
    /// Verdict colours, always paired with a symbol and text, never alone.
    static let good = Color.green, caution = Color.orange, bad = Color.red
}

/// Animation curves. Views use these (they respect Reduce Motion through `Motion.animation`).
enum Motion {
    static let state: Animation = .smooth(duration: 0.25)
    static let quick: Animation = .snappy(duration: 0.18)
    /// The animation to use, or none when Reduce Motion is on.
    static func animation(_ base: Animation, reduceMotion: Bool) -> Animation? { reduceMotion ? nil : base }
}
