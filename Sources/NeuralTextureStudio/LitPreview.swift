import AppKit
import NeuralTextureKit
import RealityKit
import SwiftUI

/// The material lit in RealityKit on a sphere, rounded cube or tiled plane: source, neural, or both side by side.
struct LitPreview: View {
    let document: MaterialDocument
    @State private var scene = LitScene()
    @AppStorage("NTSLitCompare") private var compare: LitCompare = .split
    @AppStorage("NTSLitShape") private var shape: LitShape = .sphere
    @AppStorage("NTSLitLighting") private var lighting: LitLighting = .studio
    @AppStorage("NTSLitTiling") private var tiling = 2
    @State private var emission: Float = 1
    @State private var rotateLight = false
    @State private var yaw: Float = 0.6
    @State private var pitch: Float = 0.3
    @State private var dragStart: SIMD2<Float>?
    @State private var zoom: Float = 1
    @State private var zoomStart: Float?

    var body: some View {
        RealityView { [scene] content in
            scene.install(in: &content)
        }
        .realityViewCameraControls(.none)
        .contentShape(Rectangle())
        .gesture(orbitGesture)
        .simultaneousGesture(MagnifyGesture()
            .onChanged { v in
                if zoomStart == nil { zoomStart = zoom }
                setZoom((zoomStart ?? 1) * Float(v.magnification))
            }
            .onEnded { _ in zoomStart = nil })
        .onTapGesture(count: 2) { resetView() }
        .background(LitScrollWheel { delta in setZoom(zoom * exp(Float(delta) * 0.004)) })
        .overlay(alignment: .top) {
            VStack(spacing: 10) {
                controls
                if compare == .split { sideLabels }
            }
            .padding(.horizontal, 14)
            .padding(.top, Pane.topInset + 6)
        }
        .overlay { placeholder }
        .task(id: sourceKey) { await loadSource() }
        .task(id: neuralKey) { await loadNeural() }
        .task(id: lighting) { await scene.set(lighting: lighting) }
        .onAppear {
            scene.set(shape: shape)
            scene.set(compare: compare, neuralReady: neuralReady)
            scene.set(tiling: Float(tiling), emissiveIntensity: emission)
            scene.orbit(yaw: yaw, pitch: pitch)
            scene.zoom(zoom)
            scene.rotatesLight = rotateLight
        }
        .onChange(of: shape) { scene.set(shape: shape) }
        .onChange(of: compare) { scene.set(compare: compare, neuralReady: neuralReady) }
        .onChange(of: neuralReady) { scene.set(compare: compare, neuralReady: neuralReady) }
        .onChange(of: tiling) { scene.set(tiling: Float(tiling), emissiveIntensity: emission) }
        .onChange(of: emission) { scene.set(tiling: Float(tiling), emissiveIntensity: emission) }
        .onChange(of: rotateLight) {
            scene.rotatesLight = rotateLight
            if !rotateLight { scene.resetLight() }
        }
    }

    // MARK: Interaction

    private var orbitGesture: some Gesture {
        DragGesture(minimumDistance: 1)
            .onChanged { v in
                if dragStart == nil { dragStart = [yaw, pitch] }
                let start = dragStart ?? [yaw, pitch]
                yaw = start.x + Float(v.translation.width) * 0.01
                pitch = min(max(start.y + Float(v.translation.height) * 0.01, -1.45), 1.45)
                scene.orbit(yaw: yaw, pitch: pitch)
            }
            .onEnded { _ in dragStart = nil }
    }

    private func setZoom(_ z: Float) {
        zoom = min(max(z, 0.4), 3.5)
        scene.zoom(zoom)
    }

    private func resetView() {
        yaw = 0.6; pitch = 0.3
        scene.orbit(yaw: yaw, pitch: pitch)
        setZoom(1)
    }

    // MARK: Controls

    private var controls: some View {
        GlassEffectContainer(spacing: 6) {
            HStack(spacing: 6) {
                Picker("Compare", selection: $compare) {
                    ForEach(LitCompare.allCases) { c in Image(systemName: c.symbol).help(c.title).tag(c) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                .help("Source, neural, or both side by side")

                Menu {
                    Picker("Shape", selection: $shape) {
                        ForEach(LitShape.allCases) { s in Label(s.title, systemImage: s.symbol).tag(s) }
                    }
                    .pickerStyle(.inline)
                    if shape == .plane {
                        Picker("Tiling", selection: $tiling) {
                            ForEach([1, 2, 3, 4, 8], id: \.self) { n in Text("\(n) × \(n)").tag(n) }
                        }
                    }
                } label: { Image(systemName: shape.symbol) }
                .menuIndicator(.hidden)
                .fixedSize()
                .help("Shape" + (shape == .plane ? " and UV tiling" : ""))

                Menu {
                    Picker("Lighting", selection: $lighting) {
                        ForEach(LitLighting.allCases) { l in Label(l.title, systemImage: l.symbol).tag(l) }
                    }
                    .pickerStyle(.inline)
                    if hasEmissive {
                        Picker("Emission", selection: $emission) {
                            ForEach([Float(0), 0.5, 1, 2, 4, 8], id: \.self) { e in Text(e == 0 ? "Off" : "\(e.formatted()) ×").tag(e) }
                        }
                    }
                } label: { Image(systemName: lighting.symbol) }
                .menuIndicator(.hidden)
                .fixedSize()
                .help("Lighting preset" + (hasEmissive ? " and emission" : ""))

                Button { rotateLight.toggle() } label: {
                    Image(systemName: rotateLight ? "rotate.3d.fill" : "rotate.3d")
                }
                .help(rotateLight ? "Stop rotating the light" : "Rotate the light slowly")

                Button { resetView() } label: { Image(systemName: "scope") }
                    .help("Reset the view (double-click the preview)")
            }
            .buttonStyle(.glass)
        }
    }

    private var sideLabels: some View {
        HStack {
            Text("Source").padding(.horizontal, 12).padding(.vertical, 6).glassEffect(.regular, in: .capsule)
            Spacer(minLength: 8)
            Text(neuralReady ? neuralLabel : "Neural").padding(.horizontal, 12).padding(.vertical, 6).glassEffect(.regular, in: .capsule)
        }
        .font(.callout.weight(.medium))
        .lineLimit(1)
        .allowsHitTesting(false)
    }

    @ViewBuilder private var placeholder: some View {
        if !neuralReady && compare != .source {
            HStack(spacing: 0) {
                if compare == .split { Color.clear }
                Text(neuralPlaceholder)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding(12)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .allowsHitTesting(false)
        }
    }

    private var neuralLabel: String {
        document.state == .training ? "Neural (live)" : "Neural · \(document.settings.density.title)"
    }
    private var neuralPlaceholder: String {
        switch document.state {
        case .training: "Waiting for the first snapshot…"
        case .loading: "Loading…"
        default: "Train to see the neural material lit"
        }
    }

    // MARK: Textures

    private var neuralReady: Bool { !document.decoded.isEmpty }
    private var hasEmissive: Bool { document.mipChain.first?.layout.entry(for: .emissive) != nil }

    /// Changes when the source maps change (roles, size, or contents), not on every neural snapshot.
    private var sourceKey: String {
        guard let first = document.mipChain.first else { return "\(document.id)-none" }
        let t = first.texels
        let step = max(t.count / 32, 1)
        var fingerprint: Float = 0
        for i in stride(from: 0, to: t.count, by: step) { fingerprint += t[i] * Float(i % 7 + 1) }
        return "\(document.id)-\(first.size)-\(first.layout.roles.map(\.rawValue))-\(document.mipChain.count)-\(fingerprint)"
    }
    private var neuralKey: String { "\(document.id)-\(document.decodeGeneration)-\(document.decoded.count)" }

    private func loadSource() async {
        let chain = document.mipChain
        guard let first = chain.first else { scene.setMaterial(nil, for: .source); return }
        let (layout, size) = (first.layout, first.size)
        let set = await Task.detached(priority: .userInitiated) {
            LitTextures.images(levels: chain.map(\.texels), layout: layout, size: size)
        }.value
        guard !Task.isCancelled else { return }
        var material: PhysicallyBasedMaterial?
        if let set { material = try? await LitTextures.material(from: set) }
        guard !Task.isCancelled else { return }
        scene.setMaterial(material, for: .source)
    }

    private func loadNeural() async {
        let decoded = document.decoded
        guard !decoded.isEmpty,
              let layout = document.mipChain.first?.layout ?? document.model?.layout,
              let size = document.mipChain.first?.size ?? document.model?.size else {
            scene.setMaterial(nil, for: .neural); return
        }
        let set = await Task.detached(priority: .userInitiated) {
            LitTextures.images(levels: decoded, layout: layout, size: size)
        }.value
        guard !Task.isCancelled else { return }
        var material: PhysicallyBasedMaterial?
        if let set { material = try? await LitTextures.material(from: set) }
        guard !Task.isCancelled else { return }
        scene.setMaterial(material, for: .neural)
    }
}

/// Scroll-wheel / trackpad scroll zoom for the preview. A pass-through background view with a local event
/// monitor, so it never takes clicks or drags from the RealityView above it.
struct LitScrollWheel: NSViewRepresentable {
    var onScroll: @MainActor (CGFloat) -> Void

    func makeNSView(context: Context) -> CatcherView {
        let view = CatcherView()
        view.onScroll = onScroll
        return view
    }

    func updateNSView(_ view: CatcherView, context: Context) { view.onScroll = onScroll }

    static func dismantleNSView(_ view: CatcherView, coordinator: ()) { view.stopMonitoring() }

    final class CatcherView: NSView {
        var onScroll: (@MainActor (CGFloat) -> Void)?
        private var monitor: Any?

        override func hitTest(_ point: NSPoint) -> NSView? { nil }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            stopMonitoring()
            guard window != nil else { return }
            monitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
                let consumed = MainActor.assumeIsolated { self?.handle(event) ?? false }
                return consumed ? nil : event
            }
        }

        func stopMonitoring() {
            if let monitor { NSEvent.removeMonitor(monitor) }
            monitor = nil
        }

        private func handle(_ event: NSEvent) -> Bool {
            guard let window, event.window === window, !isHiddenOrHasHiddenAncestor,
                  bounds.contains(convert(event.locationInWindow, from: nil)) else { return false }
            let delta = event.scrollingDeltaY * (event.hasPreciseScrollingDeltas ? 1 : 10)
            guard delta != 0 else { return false }
            onScroll?(delta)
            return true
        }
    }
}
