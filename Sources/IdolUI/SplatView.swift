// SplatView.swift - RealityKit viewer of the generated splat (drag to orbit, scroll or pinch to zoom)
// Copyright 2026 Vincent Gourbin

import IdolCore
import RealityKit
import SwiftUI

/// A SwiftUI view showing a splat: drag to turn it, scroll or pinch to zoom. Change `id` to swap the object.
/// It opens on the side of the input image when given its `camera` (`IdolResult.camera`, or a saved
/// `<name>_camera.json`), else on a three-quarter front view; the object fills the frame either way.
@available(macOS 27.0, iOS 27.0, visionOS 27.0, *)
public struct SplatView: View {
    let cloud: GaussianCloud?
    let version: Int
    let camera: CameraPose?

    public init(cloud: GaussianCloud?, id version: Int, camera: CameraPose? = nil) {
        self.cloud = cloud
        self.version = version
        self.camera = camera
    }

    #if os(macOS) || os(iOS)
    // Our own controls, not `.realityViewCameraControls(.orbit)`: that one ignores the scroll wheel, turns around the
    // scene's origin rather than the object, and puts the camera inside the object if given it as `cameraTarget`.
    /// nil until the user moves it: the opening view.
    @State private var orbit: OrbitCamera?
    @State private var framing = FramingCache()
    #if os(iOS)
    @State private var lastDrag = CGSize.zero
    @State private var lastPinch: CGFloat = 1
    #endif

    public var body: some View {
        GeometryReader { geometry in
            RealityView { content in
                content.camera = .virtual
                content.add(SplatScene.root())
                let eye = PerspectiveCamera()
                eye.name = SplatScene.cameraName
                eye.camera.fieldOfViewInDegrees = OrbitCamera.fieldOfView
                eye.camera.fieldOfViewOrientation = .vertical
                // A flat curve: RealityView's default one darkens the splat, whose colours are final (display
                // values, as in the picture) — `SplatRenderer` turns tone mapping off for the same reason.
                eye.components.set(ToneMappingComponent(exposure: 0, toeStrength: 0, toeLength: 0,
                                                        shoulderStrength: 0, shoulderLength: 0, shoulderAngle: 0))
                content.add(eye)
            } update: { content in
                SplatScene.update(content.entities.first { $0.name == SplatScene.rootName }, cloud: cloud, version: version)
                let orbit = orbit ?? OrbitCamera(camera)
                guard let framing = framing.of(cloud, version: version), let eye = content.entities.first(where: { $0.name == SplatScene.cameraName }) else { return }
                let aspect = Float(geometry.size.width / max(geometry.size.height, 1))
                let distance = framing.distance(direction: orbit.direction, aspect: aspect) / orbit.zoom
                eye.look(at: framing.center, from: framing.center + orbit.direction * distance, relativeTo: nil)
            }
            .realityViewCameraControls(.none)       // whatever the host app sets
            #if os(macOS)
            .overlay(OrbitInput(drag: { x, y in move { $0.drag(x: x, y: y) } }, magnify: { f in move { $0.magnify(by: f) } }))
            #else
            .gesture(DragGesture(minimumDistance: 1).onChanged { g in
                let (x, y) = (Float(g.translation.width - lastDrag.width), Float(g.translation.height - lastDrag.height))
                move { $0.drag(x: x, y: y) }
                lastDrag = g.translation
            }.onEnded { _ in lastDrag = .zero })
            .simultaneousGesture(MagnifyGesture().onChanged { g in
                let factor = Float(g.magnification / lastPinch)
                move { $0.magnify(by: factor) }
                lastPinch = g.magnification
            }.onEnded { _ in lastPinch = 1 })
            #endif
        }
        .background(Color(white: 0.05))
        .onChange(of: version) { orbit = nil }
        .onChange(of: camera) { orbit = nil }
    }

    private func move(_ change: (inout OrbitCamera) -> Void) {
        var moved = orbit ?? OrbitCamera(camera)
        change(&moved)
        orbit = moved
    }
    #else
    public var body: some View {
        RealityView { content in
            content.add(SplatScene.root())
        } update: { content in
            SplatScene.update(content.entities.first { $0.name == SplatScene.rootName }, cloud: cloud, version: version)
        }
        .background(Color(white: 0.05))
    }
    #endif
}

@available(macOS 27.0, iOS 27.0, visionOS 27.0, *)
@MainActor
enum SplatScene {
    static let rootName = "splat-root", cameraName = "splat-camera"

    static func root() -> Entity {
        let root = Entity()
        root.name = rootName
        return root
    }

    static func update(_ root: Entity?, cloud: GaussianCloud?, version: Int) {
        guard let root, root.components[VersionComponent.self]?.version != version else { return }
        root.children.removeAll()
        if let cloud, let entity = try? SplatEntity.make(cloud) { root.addChild(entity) }
        root.components.set(VersionComponent(version: version))
    }
}

/// The framing of the current cloud, computed once per version (it reads every Gaussian).
@MainActor
private final class FramingCache {
    private var version: Int?
    private var framing: SplatFraming?

    func of(_ cloud: GaussianCloud?, version: Int) -> SplatFraming? {
        guard let cloud else { return nil }
        if self.version != version || framing == nil {
            framing = SplatFraming(cloud)
            self.version = version
        }
        return framing
    }
}

struct VersionComponent: Component {
    let version: Int
}

#if os(macOS)
/// Mouse and trackpad: SwiftUI has no scroll-wheel gesture.
private struct OrbitInput: NSViewRepresentable {
    let drag: (Float, Float) -> Void
    let magnify: (Float) -> Void

    func makeNSView(context: Context) -> InputView { InputView() }
    func updateNSView(_ view: InputView, context: Context) { view.drag = drag; view.zoom = magnify }

    final class InputView: NSView {
        var drag: (Float, Float) -> Void = { _, _ in }
        var zoom: (Float) -> Void = { _ in }

        override var mouseDownCanMoveWindow: Bool { false }
        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
        private var last = NSPoint.zero
        override func mouseDown(with event: NSEvent) { last = event.locationInWindow }
        override func mouseDragged(with event: NSEvent) {
            let p = event.locationInWindow      // y up
            drag(Float(p.x - last.x), Float(last.y - p.y))
            last = p
        }
        override func magnify(with event: NSEvent) { zoom(Float(1 + event.magnification)) }
        override func scrollWheel(with event: NSEvent) {
            // points on a trackpad, lines on a wheel
            zoom(exp(Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.005 : 0.08)))
        }
    }
}
#endif
