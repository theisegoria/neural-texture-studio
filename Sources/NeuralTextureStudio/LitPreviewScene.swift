import AppKit
import NeuralTextureKit
import RealityKit
import SwiftUI

enum LitShape: String, CaseIterable, Identifiable {
    case sphere, cube, plane
    var id: String { rawValue }
    var title: String {
        switch self {
        case .sphere: "Sphere"
        case .cube: "Rounded Cube"
        case .plane: "Tiled Plane"
        }
    }
    var symbol: String {
        switch self {
        case .sphere: "circle"
        case .cube: "cube"
        case .plane: "square.grid.3x3"
        }
    }
}

enum LitCompare: String, CaseIterable, Identifiable {
    case source, neural, split
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var symbol: String {
        switch self {
        case .source: "photo"
        case .neural: "brain"
        case .split: "rectangle.split.2x1"
        }
    }
}

/// The RealityKit stage for the lit preview: two objects (source, neural), a shared light rig and a fixed camera.
/// Meshes are cached per shape; materials are swapped in place when new textures arrive.
@MainActor
final class LitScene {
    enum Side { case source, neural }

    private let stage = Entity()
    private let camera = PerspectiveCamera()
    private let rig = Entity()
    private let key = DirectionalLight()
    private let fill = DirectionalLight()
    private let ibl = Entity()
    private let sourceObject = ModelEntity()
    private let neuralObject = ModelEntity()
    private var meshes: [LitShape: MeshResource] = [:]
    private var materials: [Side: PhysicallyBasedMaterial] = [:]
    private var environments: [LitLighting: EnvironmentResource] = [:]
    private var updates: EventSubscription?
    private var installed = false

    private(set) var shape: LitShape = .sphere
    private var compare: LitCompare = .split
    private var neuralReady = false
    private var tiling: Float = 2
    private var emissiveIntensity: Float = 1
    private var yaw: Float = 0.6, pitch: Float = 0.3
    private var lighting: LitLighting?
    var rotatesLight = false
    private var lightAngle: Float = 0

    /// Called once from `RealityView`'s make closure.
    func install(in content: inout RealityViewCameraContent) {
        if !installed {
            installed = true
            camera.camera.fieldOfViewInDegrees = 30
            camera.position = [0, 0, 2.7]
            stage.addChild(sourceObject)
            stage.addChild(neuralObject)
            rig.addChild(key); rig.addChild(fill); rig.addChild(ibl)
            key.shadow = DirectionalLightComponent.Shadow(maximumDistance: 4, depthBias: 1)
            for object in [sourceObject, neuralObject] {
                object.model = ModelComponent(mesh: mesh(for: shape), materials: [SimpleMaterial(color: .gray, roughness: 0.6, isMetallic: false)])
                object.components.set(ImageBasedLightReceiverComponent(imageBasedLight: ibl))
            }
            layout()
        }
        content.add(stage)
        content.add(rig)
        content.add(camera)
        updates = content.subscribe(to: SceneEvents.Update.self, on: nil, componentType: nil) { [weak self] event in
            MainActor.assumeIsolated { self?.tick(Float(event.deltaTime)) }
        }
    }

    private func tick(_ dt: Float) {
        guard rotatesLight else { return }
        lightAngle += dt * 0.5
        rig.orientation = simd_quatf(angle: lightAngle, axis: [0, 1, 0])
    }

    func resetLight() { lightAngle = 0; rig.orientation = simd_quatf() }

    // MARK: Layout

    func set(compare: LitCompare, neuralReady: Bool) {
        self.compare = compare; self.neuralReady = neuralReady
        layout()
    }

    func set(shape: LitShape) {
        guard shape != self.shape else { return }
        self.shape = shape
        let m = mesh(for: shape)
        sourceObject.model?.mesh = m
        neuralObject.model?.mesh = m
        applyMaterials()
        orient()
    }

    func set(tiling: Float, emissiveIntensity: Float) {
        self.tiling = tiling; self.emissiveIntensity = emissiveIntensity
        applyMaterials()
    }

    func orbit(yaw: Float, pitch: Float) {
        self.yaw = yaw; self.pitch = pitch
        orient()
    }

    func zoom(_ z: Float) { stage.scale = SIMD3(repeating: z) }

    private func layout() {
        let split = compare == .split
        sourceObject.isEnabled = compare != .neural
        neuralObject.isEnabled = compare != .source && neuralReady
        sourceObject.position = split ? [-0.62, 0, 0] : .zero
        neuralObject.position = split ? [0.62, 0, 0] : .zero
        // Split frames both objects across the width; single frames one object by height.
        camera.camera.fieldOfViewOrientation = split ? .horizontal : .vertical
        camera.camera.fieldOfViewInDegrees = split ? 52 : 30
    }

    private func orient() {
        // The objects turn together (a turntable orbit), so both sides always show the same view.
        let user = simd_quatf(angle: pitch, axis: [1, 0, 0]) * simd_quatf(angle: yaw, axis: [0, 1, 0])
        let base = shape == .plane ? simd_quatf(angle: .pi / 2.6, axis: [1, 0, 0]) : simd_quatf()
        sourceObject.orientation = user * base
        neuralObject.orientation = user * base
    }

    private func mesh(for shape: LitShape) -> MeshResource {
        if let m = meshes[shape] { return m }
        let m: MeshResource = switch shape {
        case .sphere: .generateSphere(radius: 0.5)
        case .cube: .generateBox(size: 0.78, cornerRadius: 0.09)
        case .plane: .generatePlane(width: 1.25, depth: 1.25)
        }
        meshes[shape] = m
        return m
    }

    // MARK: Materials

    func setMaterial(_ material: PhysicallyBasedMaterial?, for side: Side) {
        materials[side] = material
        applyMaterials()
    }

    private func applyMaterials() {
        // The sphere's U spans 360° and V 180°, so U repeats twice for square texels; the plane uses the tiling control.
        let scale: SIMD2<Float> = switch shape {
        case .sphere: [2, 1]
        case .cube: [1, 1]
        case .plane: [tiling, tiling]
        }
        for (side, object) in [(Side.source, sourceObject), (.neural, neuralObject)] {
            guard var m = materials[side] else {
                object.model?.materials = [SimpleMaterial(color: .gray, roughness: 0.6, isMetallic: false)]
                continue
            }
            m.textureCoordinateTransform = .init(scale: scale)
            m.emissiveIntensity = emissiveIntensity
            object.model?.materials = [m]
        }
    }

    // MARK: Lighting

    func set(lighting preset: LitLighting) async {
        guard preset != lighting else { return }
        lighting = preset
        let (k, f) = (preset.key, preset.fill)
        key.light = DirectionalLightComponent(color: Self.color(k.color), intensity: k.lux)
        fill.light = DirectionalLightComponent(color: Self.color(f.color), intensity: f.lux)
        key.look(at: .zero, from: preset.keyDirection * 3, relativeTo: rig)
        fill.look(at: .zero, from: preset.fillDirection * 3, relativeTo: rig)

        if environments[preset] == nil {
            let image = await Task.detached(priority: .userInitiated) { LitTextures.environmentImage(preset) }.value
            if let image, let env = try? await EnvironmentResource(equirectangular: image, options: .init(samplingQuality: .normal)) {
                environments[preset] = env
            }
        }
        guard lighting == preset else { return }
        if let env = environments[preset] {
            var component = ImageBasedLightComponent(source: .single(env), intensityExponent: preset.iblExposure)
            component.inheritsRotation = true
            ibl.components.set(component)
        } else {
            ibl.components.remove(ImageBasedLightComponent.self)
        }
    }

    private static func color(_ c: SIMD3<Float>) -> NSColor {
        NSColor(red: CGFloat(c.x), green: CGFloat(c.y), blue: CGFloat(c.z), alpha: 1)
    }
}
