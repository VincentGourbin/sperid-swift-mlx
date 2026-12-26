// OutputTests.swift - activations, PLY layout, camera decoding
// Copyright 2026 Vincent Gourbin

import Foundation
import simd
import Testing
@testable import IdolCore

@Suite("Output")
struct OutputTests {
    static func oneGaussian() -> GaussianCloud {
        GaussianCloud.activate(rawXYZ: [0.5, 0.5, 1.0], featuresDC: [0.1, 0.2, 0.3], rawScaling: [0, 0, 0],
                               rawRotation: [0, 0, 0, 0], rawOpacity: [0],
                               scalingBias: 0.004, opacityBias: 0.1, minimumKernelSize: 0.0009)
    }

    @Test func activationsUseTheBiases() {
        let g = Self.oneGaussian()
        #expect(g.xyz == [0, 0, 0.5])
        #expect(abs(g.opacity[0] - 0.1) < 1e-6)  // σ(σ⁻¹(0.1))
        let expectedScale = (0.004 * 0.004 + 0.0009 * 0.0009).squareRoot()
        #expect(abs(Double(g.scaling[0]) - expectedScale) < 1e-7)
        #expect(g.rotation == [1, 0, 0, 0])
    }

    @Test func plyHeaderIsTheStandard3DGSLayout() {
        let h = PLYWriter.header(vertexCount: 2)
        #expect(h.hasPrefix("ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\n"))
        #expect(h.hasSuffix("property float rot_3\nend_header\n"))
        #expect(PLYWriter.propertyNames.count == 17)
    }

    @Test func plyTurnsZUpIntoYUp() {
        let g = Self.oneGaussian()
        let v = PLYWriter.vertex(g, 0)
        #expect(v[0] == 0 && v[1] == -0.5 && v[2] == 0)        // (x, -z, y)
        let a = Float(0.5).squareRoot()
        #expect(abs(v[13] - a) < 1e-6 && abs(v[14] - a) < 1e-6)  // identity → 90° about x
        #expect(abs(v[9] - log(Float(0.1) / 0.9)) < 1e-5)       // logit opacity
        let data = PLYWriter.data(g)
        #expect(data.count == PLYWriter.header(vertexCount: 1).utf8.count + 17 * 4)
    }

    @Test func cameraMatchesThePythonFormula() {
        // decode_camera([0.3, 0.8, 0.2, 0.5, 0.4]) in Python
        let c = CameraPose(latent: [0.3, 0.8, 0.2, 0.5, 0.4])
        #expect(abs(c.yaw - 0.3587706702705722) < 1e-6)
        #expect(abs(c.pitch - 0.2299421051869875) < 1e-6)
        #expect(abs(c.radius - 2) < 1e-6 && abs(c.fov - 22.61986494804043) < 1e-5)
        let ortho = CameraPose(latent: [0, 0, 1, 0, 0.4])
        #expect(ortho.radius == 1000 && abs(ortho.fov - 0.04583662116584617) < 1e-6)
    }
}

@Suite("PLYRoundTrip")
struct PLYRoundTripTests {
    @Test func readerInvertsWriter() throws {
        let cloud = GaussianCloud.activate(
            rawXYZ: [0.1, 0.7, 0.3, 0.9, 0.2, 0.5], featuresDC: [0.1, 0.2, 0.3, -0.4, 0.5, 0.6],
            rawScaling: [0.1, -0.2, 0.3, 1, 2, -1], rawRotation: [0.1, 0.2, -0.3, 0.4, -0.5, 0.1, 0.2, 0.3],
            rawOpacity: [0.5, -2], scalingBias: 0.004, opacityBias: 0.1, minimumKernelSize: 0.0009)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).ply")
        defer { try? FileManager.default.removeItem(at: url) }
        try PLYWriter.write(cloud, to: url)
        let back = try PLYReader.read(url)
        for (a, b) in [(cloud.xyz, back.xyz), (cloud.featuresDC, back.featuresDC), (cloud.scaling, back.scaling),
                       (cloud.rotation, back.rotation), (cloud.opacity, back.opacity)] {
            #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-5 * max(1, abs($0)) })
        }
    }
}

@Suite("ViewerCamera")
struct ViewerCameraTests {
    /// A 0.4 × 0.8 × 0.2 box (z-up), off centre, with a few stray haze Gaussians far away.
    static func box() -> GaussianCloud {
        var xyz: [Float] = [], opacity: [Float] = []
        for x in 0...10 { for y in 0...10 { for z in 0...10 {
            xyz += [Float(x) * 0.04, Float(y) * 0.02 - 0.3, Float(z) * 0.08 - 0.4]
            opacity.append(0.9)
        } } }
        for _ in 0..<50 { xyz += [3, 3, 3]; opacity.append(0.02) }
        let n = opacity.count
        return GaussianCloud(xyz: xyz, featuresDC: .init(repeating: 0, count: 3 * n), scaling: .init(repeating: 0.01, count: 3 * n),
                             rotation: (0..<n).flatMap { _ in [Float(1), 0, 0, 0] }, opacity: opacity)
    }

    @Test func viewerOpensOnTheInputSide() {
        // yaw 90°: the camera stands on the object's +x; pitch looks from above (y-up)
        let front = OrbitCamera(CameraPose(yaw: .pi / 2, pitch: 0, radius: 2, fov: 40)).direction
        #expect(simd_distance(front, SIMD3(1, 0, 0)) < 1e-5)
        #expect(OrbitCamera(CameraPose(yaw: 1, pitch: 0.5, radius: 2, fov: 40)).direction.y > 0.4)
        // straight above would leave "up" undefined
        #expect(OrbitCamera(CameraPose(yaw: 0, pitch: .pi / 2, radius: 2, fov: 40)).pitch < .pi / 2 - 0.05)
    }

    @Test(arguments: [Float(1), 0.4, 2.5]) func viewerFramesTheObject(aspect: Float) {
        let framing = SplatFraming(Self.box())
        #expect(simd_distance(framing.center, SIMD3(0.2, 0, 0.2)) < 0.01)      // the haze is ignored
        let d = OrbitCamera(CameraPose(yaw: 1.1, pitch: 0.3, radius: 1000, fov: 0.1)).direction
        let distance = framing.distance(direction: d, aspect: aspect)
        let right = normalize(cross(SIMD3(0, 1, 0), d)), up = cross(d, right)
        let t = tan(OrbitCamera.fieldOfView * .pi / 360)
        let extents = framing.points.map { p in
            max(abs(dot(p, up)), abs(dot(p, right)) / aspect) / (distance - dot(p, d)) / t
        }
        #expect(extents.max()! > 0.84 && extents.max()! < 1)        // whole object in the frame
        #expect(extents.count { $0 > OrbitCamera.fill + 1e-3 } <= extents.count / 200)      // but the trimmed tail
    }

    @Test func viewerDragAndZoomStayInRange() {
        var camera = OrbitCamera(CameraPose(yaw: .pi / 2, pitch: 0, radius: 2, fov: 40))
        camera.drag(x: 10, y: 0)
        #expect(camera.direction.z > 0)         // camera to its left: the object follows the pointer to the right
        camera.drag(x: 0, y: 10_000)
        #expect(camera.direction.y > 0.9 && camera.pitch < .pi / 2)
        camera.magnify(by: 1.5)
        #expect(camera.zoom == 1.5)
        camera.magnify(by: 1000); camera.magnify(by: 0); camera.magnify(by: .nan)
        #expect(camera.zoom == 4)
    }
}
