import AppKit
import NeuralTextureKit
import SwiftUI

/// The empty state: what the app does, the drop zone with the primary actions, and the sample.
struct WelcomeView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        ZStack {
            StudioBackdrop()
            ScrollView {
                VStack(spacing: 30) {
                    VStack(spacing: 12) {
                        Image(nsImage: NSApp.applicationIconImage)
                            .resizable().frame(width: 112, height: 112)
                            .shadow(color: .black.opacity(0.35), radius: 18, y: 10)
                        Text("Neural Texture Studio")
                            .font(.largeTitle.weight(.bold))
                            .accessibilityAddTraits(.isHeader)
                            .foregroundStyle(.white)
                        Text("Compress whole PBR material sets into one small neural texture,\ntrained on your Mac and decoded anywhere with a few lines of shader code.")
                            .font(.title3).multilineTextAlignment(.center).foregroundStyle(.white.opacity(0.72))
                    }

                    DropZone()

                    HStack(spacing: 14) {
                        Step(number: 1, title: "Import", detail: "A folder of albedo, normal, roughness, AO, height, metallic, emissive, bent normal and cavity maps.", symbol: "square.and.arrow.down")
                        Step(number: 2, title: "Train", detail: "Latent grids and a tiny shared network learn every channel and mip at once, on the GPU.", symbol: "brain")
                        Step(number: 3, title: "Ship", detail: "An open .ntex file plus a drop-in Metal shader and C decoder for your engine.", symbol: "shippingbox")
                    }
                    .frame(maxWidth: 820)

                    SampleCard(title: DemoMaterial.name, detail: "A procedural painted-metal material with all nine channels. Pre-trained, so you can compare at once, or train it yourself in about a minute.",
                               symbol: "square.grid.3x3.fill") { studio.addDemo() }
                        .frame(maxWidth: 820)
                }
                .padding(.horizontal, 40).padding(.vertical, 56)
                .frame(maxWidth: .infinity)
            }
            .scrollIndicators(.hidden)
        }
        // The welcome stage is always dark, so its controls render as on a dark surface in both appearances.
        .environment(\.colorScheme, .dark)
        .navigationTitle("Welcome")
    }
}

/// The deep gradient behind the viewer and the welcome screen, extended under the sidebar.
struct StudioBackdrop: View {
    var body: some View {
        RadialGradient(colors: [Palette.canvasTop, Palette.canvasBottom],
                       center: .init(x: 0.5, y: 0.42), startRadius: 40, endRadius: 900)
            .ignoresSafeArea()
            .backgroundExtensionEffect()
    }
}

struct DropZone: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "square.stack.3d.down.right").font(.system(size: 34, weight: .light)).foregroundStyle(.white.opacity(0.85))
            Text("Drop a material folder here").font(.title3.weight(.semibold)).foregroundStyle(.white)
            Text("PNG, TIFF or EXR maps, 8 or 16 bits · or a .ntex neural texture")
                .font(.callout).foregroundStyle(.white.opacity(0.6))
            GlassEffectContainer(spacing: 10) {
                HStack(spacing: 10) {
                    Button { OpenPanels.importFolder(studio) } label: { Label("Import Material…", systemImage: "square.and.arrow.down") }
                        .buttonStyle(.glassProminent)
                    Button { OpenPanels.openModel(studio) } label: { Label("Open Neural Texture…", systemImage: "doc") }
                        .buttonStyle(.glass)
                }
                .controlSize(.extraLarge)
            }
            .padding(.top, 4)
        }
        .padding(.vertical, 30).padding(.horizontal, 40)
        .frame(maxWidth: 820)
        .background {
            // Content, not a control: a quiet fill and dashed edge, so the glass buttons are the only glass.
            RoundedRectangle(cornerRadius: 28, style: .continuous).fill(.white.opacity(0.04))
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .strokeBorder(.white.opacity(0.22), style: StrokeStyle(lineWidth: 1.5, dash: [8, 6]))
        }
    }
}

struct Step: View {
    let number: Int, title: String, detail: String, symbol: String
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Image(systemName: symbol).font(.title2).foregroundStyle(.tint)
                Spacer()
                Text("\(number)").font(.caption.weight(.bold)).foregroundStyle(.white.opacity(0.5))
            }
            Text(title).font(.headline).foregroundStyle(.white)
            Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(Spacing.m + 2)
        .frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
        .background(.white.opacity(0.06), in: .rect(cornerRadius: Radius.card))
        .overlay { RoundedRectangle(cornerRadius: Radius.card).strokeBorder(.white.opacity(0.1)) }
        .accessibilityElement(children: .combine)
    }
}

struct SampleCard: View {
    let title: String, detail: String, symbol: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: symbol).font(.system(size: 26)).foregroundStyle(.tint).frame(width: 36)
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.headline).foregroundStyle(.white)
                    Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).multilineTextAlignment(.leading)
                }
                Spacer(minLength: 0)
                Image(systemName: "arrow.right.circle.fill").font(.title2).foregroundStyle(.white.opacity(0.5))
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect(cornerRadius: 22))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityIdentifier("sample-card")
        .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 22))
    }
}
