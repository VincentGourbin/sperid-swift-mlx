// OrbitCamera.swift - where a viewer's camera stands: opening view, framing, orbit and zoom (no UI)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// The camera of `IdolUI.SplatView`, y-up like the exports. Angles as `CameraPose`: yaw around the vertical, pitch
/// up. `zoom` 1 is the framed distance.
package struct OrbitCamera: Equatable, Sendable {
    package static let fieldOfView: Float = 40          // vertical, degrees: as `SplatRenderer`
    /// Share of the frame the object spans at zoom 1, in the tighter direction.
    package static let fill: Float = 0.85
    static let maximumPitch: Float = 85 * .pi / 180     // short of the poles, where "up" is undefined
    static let zoomRange: ClosedRange<Float> = 0.4...4

    package private(set) var yaw: Float
    package private(set) var pitch: Float
    package private(set) var zoom: Float = 1

    /// Facing the side of the input image. Without its camera: three quarters from the front (the model's objects
    /// face yaw ≈ 90°), slightly from above.
    package init(_ pose: CameraPose? = nil) {
        yaw = pose.map { Float($0.yaw) } ?? 65 * .pi / 180
        pitch = min(max(pose.map { Float($0.pitch) } ?? 12 * .pi / 180, -Self.maximumPitch), Self.maximumPitch)
    }

    /// From the object towards the camera.
    package var direction: SIMD3<Float> { ExtraView.direction(yaw: yaw, pitch: pitch) }

    /// A drag in points (x right, y down): the object follows the pointer.
    package mutating func drag(x: Float, y: Float) {
        yaw += x * 0.01
        pitch = min(max(pitch + y * 0.01, -Self.maximumPitch), Self.maximumPitch)
    }

    /// `factor` > 1 brings the object closer.
    package mutating func magnify(by factor: Float) {
        guard factor.isFinite, factor > 0 else { return }
        zoom = min(max(zoom * factor, Self.zoomRange.lowerBound), Self.zoomRange.upperBound)
    }
}

/// The visible points of a cloud, to frame it: a sample, without the haze.
package struct SplatFraming: Sendable {
    /// Centre of the visible object, y-up.
    package let center: SIMD3<Float>
    let points: [SIMD3<Float>]      // relative to `center`

    package init(_ cloud: GaussianCloud, sample: Int = 8192) {
        let visible = (0..<cloud.count).filter { cloud.opacity[$0] > 0.1 }
        let kept = visible.isEmpty ? Array(0..<cloud.count) : visible
        let step = max(1, kept.count / sample)
        let p = stride(from: 0, to: kept.count, by: step).map { k -> SIMD3<Float> in
            let i = 3 * kept[k]
            return SIMD3(cloud.xyz[i], cloud.xyz[i + 2], -cloud.xyz[i + 1])
        }
        guard !p.isEmpty else { center = .zero; points = []; return }
        // 0.5 % trimmed on each side: a few stray Gaussians must not shrink the object
        var c = SIMD3<Float>.zero
        for axis in 0..<3 {
            let v = p.map { $0[axis] }.sorted()
            let cut = v.count / 200
            c[axis] = (v[cut] + v[v.count - 1 - cut]) / 2
        }
        center = c
        points = p.map { $0 - c }
    }

    /// Distance from `center` at which the object spans `OrbitCamera.fill` of a frame of this aspect (width / height).
    package func distance(direction d: SIMD3<Float>, aspect: Float) -> Float {
        guard !points.isEmpty else { return 1.9 }
        let right = normalize(cross(SIMD3(0, 1, 0), d)), up = cross(d, right)
        let half = tan(OrbitCamera.fieldOfView * .pi / 360) * OrbitCamera.fill
        let needed = points.map { p in
            dot(p, d) + max(abs(dot(p, up)), abs(dot(p, right)) / max(aspect, 0.05)) / half
        }.sorted()
        return max(needed[needed.count - 1 - needed.count / 200], 0.1)
    }
}
