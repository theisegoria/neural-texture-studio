import NeuralTextureKit
import SwiftUI

/// The material lit on a sphere or plane, source against neural (placeholder until the lit preview lands).
struct LitPreview: View {
    let document: MaterialDocument
    var body: some View {
        Text("Lit preview").foregroundStyle(.secondary).frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
