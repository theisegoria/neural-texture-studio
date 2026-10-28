import AppKit
import NeuralTextureKit
import SwiftUI

/// Builds display images for one channel of one mip.
enum ChannelImages {
    /// Display RGBA for a role from `[texels][outputs]` values. Unit vectors show as stored (n + 1) / 2.
    static func rgba(_ values: [Float], layout: ChannelLayout, role: ChannelRole, texels: Int) -> [Float] {
        guard let e = layout.entry(for: role), values.count >= texels * layout.outputs else { return [] }
        var out = [Float](repeating: 1, count: texels * 4)
        let o = layout.outputs
        for i in 0..<texels {
            let base = i * o + e.firstOutput
            if e.components == 3 { for c in 0..<3 { out[i * 4 + c] = min(max(values[base + c], 0), 1) } }
            else { let v = min(max(values[base], 0), 1); out[i * 4] = v; out[i * 4 + 1] = v; out[i * 4 + 2] = v }
        }
        return out
    }

    static func image(_ rgba: [Float], extent: Int) -> CGImage? {
        guard rgba.count == extent * extent * 4 else { return nil }
        return TextureImage.makeCGImage(rgba: rgba, width: extent, height: extent, bitDepth: 8, channels: 3)
    }

    /// Per-texel error magnitude (largest component), times `gain`, through a perceptual heat ramp.
    static func difference(_ a: [Float], _ b: [Float], layout: ChannelLayout, role: ChannelRole, texels: Int, gain: Float) -> CGImage? {
        guard let e = layout.entry(for: role), a.count >= texels * layout.outputs, b.count == a.count else { return nil }
        let o = layout.outputs
        var out = [Float](repeating: 1, count: texels * 4)
        for i in 0..<texels {
            var err: Float = 0
            for c in 0..<e.components {
                let k = i * o + e.firstOutput + c
                err = max(err, abs(min(max(a[k], 0), 1) - b[k]))
            }
            let t = min(err * gain, 1)
            let rgb = heat(t)
            out[i * 4] = rgb.x; out[i * 4 + 1] = rgb.y; out[i * 4 + 2] = rgb.z
        }
        let extent = Int(Double(texels).squareRoot())
        return image(out, extent: extent)
    }

    /// Black -> indigo -> magenta -> orange -> pale yellow.
    static func heat(_ t: Float) -> SIMD3<Float> {
        let stops: [SIMD3<Float>] = [[0.0, 0.0, 0.02], [0.23, 0.06, 0.45], [0.72, 0.16, 0.48], [0.98, 0.52, 0.18], [0.99, 0.98, 0.75]]
        let x = t * Float(stops.count - 1)
        let i = min(Int(x), stops.count - 2), f = x - Float(i)
        return stops[i] + (stops[i + 1] - stops[i]) * f
    }
}

/// Zoom and pan shared by every pane, so side-by-side panes stay locked together.
@Observable @MainActor
final class ViewerCamera {
    var zoom: CGFloat = 1
    var offset: CGSize = .zero
    var hoverTexel: (x: Int, y: Int)?
    var pinnedTexel: (x: Int, y: Int)?
    func reset() { zoom = 1; offset = .zero }
}

struct TextureViewer: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument
    @State private var camera = ViewerCamera()
    @State private var wipe: CGFloat = 0.5
    @State private var images = ViewerImages()

    var body: some View {
        let extent = max(1, document.size >> studio.mip)
        GeometryReader { geo in
            ZStack {
                switch studio.viewMode {
                case .sideBySide:
                    HStack(spacing: 2) {
                        Pane(image: images.source, label: "Source", camera: camera, extent: extent)
                        Pane(image: images.neural, label: neuralLabel, camera: camera, extent: extent, placeholder: neuralPlaceholder)
                    }
                case .wipe:
                    WipePane(source: images.source, neural: images.neural, camera: camera, extent: extent, split: $wipe)
                case .difference:
                    Pane(image: images.difference, label: "|Neural − Source| × \(Int(studio.differenceGain))", camera: camera, extent: extent,
                         placeholder: neuralPlaceholder)
                case .source:
                    Pane(image: images.source, label: "Source", camera: camera, extent: extent)
                case .neural:
                    Pane(image: images.neural, label: neuralLabel, camera: camera, extent: extent, placeholder: neuralPlaceholder)
                case .lit:
                    LitPreview(document: document)
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
        }
        .background(Color.black.opacity(0.35))
        .overlay(alignment: .bottomLeading) {
            TexelInspector(document: document, camera: camera)
                .padding(14)
        }
        .overlay(alignment: .bottomTrailing) {
            ZoomControls(camera: camera).padding(14)
        }
        .task(id: refreshKey) { images.update(document: document, role: studio.channel, mip: studio.mip, gain: Float(studio.differenceGain)) }
    }

    private var neuralLabel: String {
        document.state == .training ? "Neural (live)" : "Neural · \(document.settings.density.title)"
    }
    private var neuralPlaceholder: String {
        switch document.state {
        case .training: "Waiting for the first snapshot…"
        case .loading: "Loading…"
        default: "Train to see the neural reconstruction"
        }
    }
    private var refreshKey: String {
        "\(document.id)-\(studio.channel.rawValue)-\(studio.mip)-\(document.decodeGeneration)-\(document.mipChain.count)-\(studio.differenceGain)"
    }
}

@Observable @MainActor
final class ViewerImages {
    var source: CGImage?
    var neural: CGImage?
    var difference: CGImage?

    func update(document: MaterialDocument, role: ChannelRole, mip: Int, gain: Float) {
        let chain = document.mipChain, decoded = document.decoded
        let layoutMatches = !chain.isEmpty && decoded.count > mip && document.model.map { $0.layout == chain[0].layout } ?? true
        guard chain.count > mip || decoded.count > mip else { source = nil; neural = nil; difference = nil; return }
        let layout = chain.first?.layout ?? document.model?.layout
        guard let layout else { return }
        let extent = (chain.first?.size ?? document.model?.size ?? 0) >> mip
        let texels = extent * extent
        let sourceValues = chain.count > mip ? chain[mip].texels : nil
        let neuralValues = decoded.count > mip ? decoded[mip] : nil
        Task.detached(priority: .userInitiated) {
            let s = sourceValues.flatMap { ChannelImages.image(ChannelImages.rgba($0, layout: layout, role: role, texels: texels), extent: extent) }
            let n = neuralValues.flatMap { ChannelImages.image(ChannelImages.rgba($0, layout: layout, role: role, texels: texels), extent: extent) }
            var d: CGImage?
            if let a = neuralValues, let b = sourceValues, layoutMatches {
                d = ChannelImages.difference(a, b, layout: layout, role: role, texels: texels, gain: gain)
            }
            let (source, neural, difference) = (s, n, d)
            await MainActor.run { self.source = source; self.neural = neural; self.difference = difference }
        }
    }
}

/// One zoomable, pannable texture pane; reports the hovered texel to the shared camera.
struct Pane: View {
    let image: CGImage?
    let label: String
    let camera: ViewerCamera
    let extent: Int
    var placeholder: String = ""
    @State private var dragStart: CGSize?
    @State private var zoomStart: CGFloat?

    var body: some View {
        GeometryReader { geo in
            let side = min(geo.size.width, geo.size.height - Pane.topInset) * 0.94 * camera.zoom
            ZStack {
                if let image {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .interpolation(camera.zoom * min(geo.size.width, geo.size.height) / CGFloat(extent) > 2 ? .none : .medium)
                        .frame(width: side, height: side)
                        .offset(camera.offset)
                        .overlay { TexelMarker(camera: camera, extent: extent, side: side) }
                        .padding(.top, Pane.topInset)
                } else {
                    VStack(spacing: 10) {
                        Image(systemName: "square.dashed").font(.system(size: 34, weight: .light))
                        Text(placeholder).font(.callout)
                    }
                    .foregroundStyle(.secondary)
                }
            }
            .frame(width: geo.size.width, height: geo.size.height)
            .clipped()
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                switch phase {
                case .active(let p): camera.hoverTexel = texel(at: p, in: geo.size, side: side)
                case .ended: camera.hoverTexel = nil
                }
            }
            .gesture(DragGesture(minimumDistance: 2)
                .onChanged { v in
                    if dragStart == nil { dragStart = camera.offset }
                    camera.offset = CGSize(width: dragStart!.width + v.translation.width, height: dragStart!.height + v.translation.height)
                }
                .onEnded { _ in dragStart = nil })
            .simultaneousGesture(MagnifyGesture()
                .onChanged { v in
                    if zoomStart == nil { zoomStart = camera.zoom }
                    camera.zoom = min(max(zoomStart! * v.magnification, 0.25), 64)
                }
                .onEnded { _ in zoomStart = nil })
            .onTapGesture(count: 2) { withAnimation(.smooth) { camera.reset() } }
            .onTapGesture { location in
                camera.pinnedTexel = texel(at: location, in: geo.size, side: side)
            }
            .overlay(alignment: .top) {
                if !label.isEmpty { labelCapsule }
            }
        }
    }

    private var labelCapsule: some View {
        Text(label)
            .font(.callout.weight(.medium))
            .padding(.horizontal, 12).padding(.vertical, 6)
            .glassEffect(.regular, in: .capsule)
            .padding(.top, 12)
    }

    /// Room for the label and the floating channel bar above the texture.
    static let topInset: CGFloat = 96

    private func texel(at p: CGPoint, in size: CGSize, side: CGFloat) -> (x: Int, y: Int)? {
        let originX = size.width / 2 - side / 2 + camera.offset.width
        let originY = (size.height + Pane.topInset) / 2 - side / 2 + camera.offset.height
        let u = (p.x - originX) / side, v = (p.y - originY) / side
        guard u >= 0, u < 1, v >= 0, v < 1 else { return nil }
        return (min(Int(u * CGFloat(extent)), extent - 1), min(Int(v * CGFloat(extent)), extent - 1))
    }
}

/// Outlines the pinned texel when zoomed in far enough to see it.
struct TexelMarker: View {
    let camera: ViewerCamera
    let extent: Int
    let side: CGFloat
    var body: some View {
        if let t = camera.pinnedTexel, t.x < extent, t.y < extent {
            let cell = side / CGFloat(extent)
            Rectangle()
                .strokeBorder(.yellow, lineWidth: 1.5)
                .frame(width: max(cell, 4), height: max(cell, 4))
                .position(x: (CGFloat(t.x) + 0.5) * cell, y: (CGFloat(t.y) + 0.5) * cell)
                .frame(width: side, height: side)
                .offset(camera.offset)
                .allowsHitTesting(false)
        }
    }
}

struct WipePane: View {
    let source: CGImage?
    let neural: CGImage?
    let camera: ViewerCamera
    let extent: Int
    @Binding var split: CGFloat

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Pane(image: neural, label: "", camera: camera, extent: extent, placeholder: "Train to compare")
                Pane(image: source, label: "", camera: camera, extent: extent)
                    .mask(alignment: .leading) { Rectangle().frame(width: geo.size.width * split) }
                    .allowsHitTesting(false)
                Rectangle().fill(.white.opacity(0.9)).frame(width: 2)
                    .position(x: geo.size.width * split, y: geo.size.height / 2)
                    .allowsHitTesting(false)
                Image(systemName: "arrow.left.and.right")
                    .font(.callout.weight(.semibold))
                    .padding(10)
                    .glassEffect(.regular.interactive(), in: .circle)
                    .position(x: geo.size.width * split, y: geo.size.height / 2)
                    .gesture(DragGesture().onChanged { v in split = min(max(v.location.x / geo.size.width, 0.02), 0.98) })
                HStack {
                    Text("Source").padding(.horizontal, 12).padding(.vertical, 6).glassEffect(.regular, in: .capsule)
                    Spacer()
                    Text("Neural").padding(.horizontal, 12).padding(.vertical, 6).glassEffect(.regular, in: .capsule)
                }
                .font(.callout.weight(.medium))
                .padding(12)
                .frame(maxHeight: .infinity, alignment: .top)
                .allowsHitTesting(false)
            }
        }
    }
}

struct ZoomControls: View {
    let camera: ViewerCamera
    var body: some View {
        GlassEffectContainer(spacing: 6) {
            HStack(spacing: 6) {
                Button { withAnimation(.smooth) { camera.zoom = max(camera.zoom / 2, 0.25) } } label: { Image(systemName: "minus.magnifyingglass") }
                    .help("Zoom out")
                Button { withAnimation(.smooth) { camera.reset() } } label: { Text(zoomText).monospacedDigit().frame(minWidth: 44) }
                    .help("Fit (double-click the texture)")
                Button { withAnimation(.smooth) { camera.zoom = min(camera.zoom * 2, 64) } } label: { Image(systemName: "plus.magnifyingglass") }
                    .help("Zoom in")
            }
            .buttonStyle(.glass)
        }
    }
    private var zoomText: String { camera.zoom >= 1 ? "\(Int(camera.zoom))×" : String(format: "%.2g×", camera.zoom) }
}

/// Source and decoded values under the cursor (or at the clicked texel).
struct TexelInspector: View {
    @Environment(StudioModel.self) private var studio
    let document: MaterialDocument
    let camera: ViewerCamera

    var body: some View {
        if let t = camera.hoverTexel ?? camera.pinnedTexel, let layout = document.mipChain.first?.layout ?? document.model?.layout,
           let e = layout.entry(for: studio.channel) {
            let extent = document.size >> studio.mip
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: camera.hoverTexel == nil ? "pin.fill" : "scope")
                    Text("Texel \(t.x), \(t.y)").font(.callout.weight(.semibold)).monospacedDigit()
                    Text("mip \(studio.mip)").font(.caption).foregroundStyle(.secondary)
                }
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                    GridRow {
                        Text("")
                        ForEach(0..<e.components, id: \.self) { c in Text(componentName(c, e.components)).foregroundStyle(.secondary) }
                    }
                    row("Source", values(document.mipChain, t, extent, layout, e))
                    row("Neural", values(document.decoded, t, extent, layout, e))
                    if let s = values(document.mipChain, t, extent, layout, e), let n = values(document.decoded, t, extent, layout, e) {
                        row("Error", zip(n, s).map { $0 - $1 }, signed: true)
                    }
                }
                .font(.caption.monospacedDigit())
            }
            .padding(12)
            .glassEffect(.regular, in: .rect(cornerRadius: 16))
            .allowsHitTesting(false)
        }
    }

    private func componentName(_ c: Int, _ n: Int) -> String { n == 1 ? "value" : ["R", "G", "B"][c] }

    @ViewBuilder private func row(_ title: String, _ v: [Float]?, signed: Bool = false) -> some View {
        GridRow {
            Text(title).foregroundStyle(.secondary)
            if let v {
                ForEach(v.indices, id: \.self) { i in Text(signed ? String(format: "%+.4f", v[i]) : String(format: "%.4f", v[i])) }
            } else {
                Text("—")
            }
        }
    }

    private func values(_ levels: [MaterialTarget], _ t: (x: Int, y: Int), _ extent: Int, _ layout: ChannelLayout, _ e: ChannelLayout.Entry) -> [Float]? {
        values(levels.map(\.texels), t, extent, layout, e)
    }
    private func values(_ levels: [[Float]], _ t: (x: Int, y: Int), _ extent: Int, _ layout: ChannelLayout, _ e: ChannelLayout.Entry) -> [Float]? {
        guard levels.count > studio.mip, t.x < extent, t.y < extent else { return nil }
        let base = (t.y * extent + t.x) * layout.outputs + e.firstOutput
        guard levels[studio.mip].count >= base + e.components else { return nil }
        return (0..<e.components).map { levels[studio.mip][base + $0] }
    }
}
