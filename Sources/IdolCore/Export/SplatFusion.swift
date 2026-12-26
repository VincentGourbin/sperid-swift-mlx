// SplatFusion.swift - two generations of one object, from its front and from its back → one splat seen on both sides
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// How well the back generation fitted the front one.
public struct SplatFusionReport: Sendable, CustomStringConvertible {
    /// Overlap of the two solids once registered (intersection over union, 0-1).
    public var overlap: Float
    /// Mismatch of the two outlines at the seam (exclusive or over union, 0-1): the step to hide.
    public var seamMismatch: Float
    /// Correction to the half turn between the two predicted cameras, degrees, and the scale of the back.
    public var turnDegrees: Float
    public var scale: Float
    /// Colour gain applied to the back (R, G, B).
    public var gain: SIMD3<Float>
    /// Under this the two pictures probably do not show the same object, or not half a turn apart.
    public var isReliable: Bool { overlap >= 0.75 && seamMismatch <= 0.2 }

    public var description: String {
        String(format: "overlap %.2f, seam mismatch %.2f, turn %+.1f°, scale %.3f, gain %.2f %.2f %.2f%@",
               overlap, seamMismatch, turnDegrees, scale, gain.x, gain.y, gain.z, isReliable ? "" : " — poor match")
    }
}

/// Idol sees one picture: it invents the other side as a faint, smooth haze. Given a second picture taken from
/// behind, it is run again, and here the seen half of each generation is kept: the back gets real volume (a tail,
/// folded wings), in the splat itself, so every output has it (.ply, viewer, .usdz, .glb, .stl).
public enum SplatFusion {
    public static func fuse(front: GaussianCloud, camera: CameraPose, back: GaussianCloud,
                            backCamera: CameraPose) -> (cloud: GaussianCloud, report: SplatFusionReport)? {
        fuse(front: front, camera: camera, back: back, backCamera: backCamera, cells: 72)
    }

    /// `cells`: resolution of the solids compared, over the longest side.
    static func fuse(front: GaussianCloud, camera: CameraPose, back: GaussianCloud, backCamera: CameraPose,
                     cells: Int) -> (cloud: GaussianCloud, report: SplatFusionReport)? {
        guard let a = Shape(front, cells: cells), let b = Shape(back, cells: cells) else { return nil }
        // half a turn between the two pictures; the predicted cameras are a few degrees off, hence the search
        let turn = Float(backCamera.yaw - camera.yaw) - .pi
        var pose = Pose(turn: turn, scale: a.size.z / b.size.z, shift: .zero)
        pose.shift = a.centre - pose.apply(b.centre)
        var best = overlap(a, b, pose)
        var step = Pose(turn: 0.14, scale: 0.05, shift: SIMD3(repeating: 0.03))
        while step.turn > 0.003 {
            var improved = false
            for k in 0..<5 { for sign in [Float(1), -1] {
                var p = pose
                switch k {
                case 0: p.turn += sign * step.turn; p.shift += pose.apply(b.centre) - p.apply(b.centre)
                case 1: p.scale *= 1 + sign * step.scale; p.shift += pose.apply(b.centre) - p.apply(b.centre)
                default: p.shift[k - 2] += sign * step.shift[k - 2]
                }
                guard abs(p.turn - turn) < 0.45 else { continue }
                let o = overlap(a, b, p)
                if o > best { best = o; pose = p; improved = true }
            } }
            if !improved { step.turn /= 2; step.scale /= 2; step.shift /= 2 }
        }

        // the seam: a vertical plane facing the front camera, where the two outlines agree best near the middle
        let n = SIMD3<Float>(Float(sin(camera.yaw)), Float(cos(camera.yaw)), 0), side = SIMD3<Float>(n.y, -n.x, 0)
        let extent = a.extent(along: n)
        let depth = extent.upperBound - extent.lowerBound, middle = (extent.upperBound + extent.lowerBound) / 2
        var seam = (at: middle, mismatch: Float.infinity, cost: Float.infinity)
        for k in -8...8 {
            let at = middle + Float(k) / 8 * 0.2 * depth
            let m = outlineMismatch(a, b, pose, origin: n * at, side: side)
            let cost = m + 0.05 * abs(Float(k)) / 8
            if cost < seam.cost { seam = (at, m, cost) }
        }

        let band = 0.03 * depth
        /// Share of a generation at `d` on its own side of the seam: whole up to the seam, gone a band further. Both
        /// are whole at the seam itself: halving them there digs a groove.
        func share(_ d: Float) -> Float {
            let t = min(1, max(0, d / band + 1))
            return t * t * (3 - 2 * t)
        }
        // the back's outline is stretched onto the front's at the seam, less and less behind it
        let fit = OutlineFit(a, b, pose, origin: n * seam.at, side: side), reach = 0.35 * depth
        func fitted(_ p: SIMD3<Float>) -> SIMD3<Float> {
            let away = min(1, abs(simd_dot(p, n) - seam.at) / reach), w = (1 - away) * (1 - away) * (1 + 2 * away)
            return p + w * fit.shift(at: p)
        }
        // colours: one gain for the back, then what still differs around the outline is shared between the halves,
        // each fading to its own colours away from the seam
        let outline = Outline(front: front, a, back: back, b, pose, n: n, side: side, at: seam.at, width: 0.08 * depth)
        let gain = outline.gain, fade = 0.3 * depth
        func correction(_ p: SIMD3<Float>, back: Bool) -> SIMD3<Float> {
            let away = min(1, abs(simd_dot(p, n) - seam.at) / fade), w = (1 - away) * (1 - away) * (1 + 2 * away) / 2
            let l = outline.logRatio(p) * (back ? w : -w)
            return SIMD3(exp(l.x), exp(l.y), exp(l.z))
        }

        var out = GaussianCloud(xyz: [], featuresDC: [], scaling: [], rotation: [], opacity: [])
        let c0 = MeshExtraction.shC0
        func add(_ c: GaussianCloud, _ i: Int, at p: SIMD3<Float>, keep: Float, scale: Float, turn q: simd_quatf?, gain: SIMD3<Float>) {
            guard keep > 0.02 else { return }
            out.xyz += [p.x, p.y, p.z]
            for k in 0..<3 {
                let dc = c.featuresDC[3 * i + k]
                out.featuresDC.append(gain[k] == 1 ? dc : ((0.5 + c0 * dc) * gain[k] - 0.5) / c0)
                out.scaling.append(c.scaling[3 * i + k] * scale)
            }
            var r = simd_quatf(ix: c.rotation[4 * i + 1], iy: c.rotation[4 * i + 2], iz: c.rotation[4 * i + 3], r: c.rotation[4 * i])
            if let q { r = (q * r).normalized }
            out.rotation += [r.real, r.imag.x, r.imag.y, r.imag.z]
            // optical depths add up across the band, not opacities
            out.opacity.append(keep >= 1 ? c.opacity[i] : 1 - pow(1 - min(c.opacity[i], 0.9999), keep))
        }
        for i in 0..<front.count { let p = front.position(i); add(front, i, at: p, keep: share(simd_dot(p, n) - seam.at), scale: 1, turn: nil, gain: correction(p, back: false)) }
        let q = simd_quatf(angle: pose.turn, axis: SIMD3(0, 0, 1))
        for i in 0..<back.count { let p = fitted(pose.apply(back.position(i))); add(back, i, at: p, keep: share(seam.at - simd_dot(p, n)), scale: pose.scale, turn: q, gain: gain * correction(p, back: true)) }
        return (out, SplatFusionReport(overlap: best, seamMismatch: seam.mismatch, turnDegrees: (pose.turn - turn) * 180 / .pi,
                                       scale: pose.scale, gain: gain))
    }

    // MARK: - registration

    /// Back frame → front frame (z-up): a turn around the vertical, one scale, a shift.
    struct Pose {
        var turn: Float, scale: Float, shift: SIMD3<Float>
        func apply(_ p: SIMD3<Float>) -> SIMD3<Float> {
            let (c, s) = (cos(turn), sin(turn))
            return SIMD3(c * p.x - s * p.y, s * p.x + c * p.y, p.z) * scale + shift
        }
        func undo(_ q: SIMD3<Float>) -> SIMD3<Float> {
            let p = (q - shift) / scale, (c, s) = (cos(turn), sin(turn))
            return SIMD3(c * p.x + s * p.y, -s * p.x + c * p.y, p.z)
        }
    }

    /// The object as a coarse solid, softened so the overlap varies smoothly.
    struct Shape {
        let grid: Grid
        let occupancy: [Float]
        let total: Float
        let cells: [(p: SIMD3<Float>, w: Float)]
        let lo: SIMD3<Float>, hi: SIMD3<Float>
        var size: SIMD3<Float> { hi - lo }
        var centre: SIMD3<Float> { (lo + hi) / 2 }

        init?(_ cloud: GaussianCloud, cells n: Int) {
            guard let grid = OpacityField.grid(around: cloud, minimumOpacity: 0, cell: { $0.max() / Float(n) }, padding: 4) else { return nil }
            var solid = OpacityField.solid(kappa: OpacityField.extinction(cloud, grid: grid, minimumOpacity: 0), grid: grid)
            solid.keepLargestComponent()
            solid.fillCavities()
            self.grid = grid
            occupancy = grid.blur(solid.v.map { Float($0) })
            var cells: [(SIMD3<Float>, Float)] = [], lo = SIMD3<Float>(repeating: .infinity), hi = -lo, i = 0
            for z in 0..<grid.dims.z { for y in 0..<grid.dims.y { for x in 0..<grid.dims.x {
                let p = grid.position(SIMD3(Float(x), Float(y), Float(z)))
                if occupancy[i] > 0.02 { cells.append((p, occupancy[i])) }
                if solid.v[i] != 0 { lo = simd_min(lo, p); hi = simd_max(hi, p) }
                i += 1
            } } }
            guard lo.x <= hi.x else { return nil }
            self.cells = cells; self.lo = lo; self.hi = hi
            total = cells.reduce(0) { $0 + $1.1 } * pow(grid.cell, 3)
        }

        func at(_ p: SIMD3<Float>) -> Float { var v: Float = 0; grid.trilinear(p) { v += occupancy[$0] * $1 }; return v }

        func extent(along n: SIMD3<Float>) -> ClosedRange<Float> {
            var l = Float.infinity, h = -l
            for c in cells where c.w > 0.5 { let d = simd_dot(c.p, n); l = min(l, d); h = max(h, d) }
            return l...max(l, h)
        }
    }

    static func overlap(_ a: Shape, _ b: Shape, _ pose: Pose) -> Float {
        let parts = EdgeAwareSmoothing.parallelMap(32) { c in
            var s: Float = 0
            for i in stride(from: c, to: b.cells.count, by: 32) { s += min(b.cells[i].w, a.at(pose.apply(b.cells[i].p))) }
            return s
        }
        let volume = pow(b.grid.cell * pose.scale, 3), common = parts.reduce(0, +) * volume
        return common / max(1e-9, a.total + b.total * pow(pose.scale, 3) - common)
    }

    static func outlineMismatch(_ a: Shape, _ b: Shape, _ pose: Pose, origin: SIMD3<Float>, side: SIMD3<Float>) -> Float {
        var either: Float = 0, one: Float = 0
        let reach = simd_length(a.size) / 2, step = a.grid.cell
        let mid = a.centre
        for u in stride(from: -reach, through: reach, by: step) { for z in stride(from: a.lo.z - 0.05, through: a.hi.z + 0.05, by: step) {
            let p = origin + side * (simd_dot(mid, side) + u) + SIMD3(0, 0, z)
            let inA = a.at(p) > 0.5, inB = b.at(pose.undo(p)) > 0.5
            if inA || inB { either += 1 }
            if inA != inB { one += 1 }
        } }
        return one / max(1, either)
    }

    /// Brings the back's outline at the seam onto the front's: top and bottom first, then left and right at every
    /// height (a base, a neck, shoulders each keep their own correction), at most 6 % of the object.
    struct OutlineFit {
        static let rows = 96
        var bottom: Float = 0, height: Float = 1
        var low: Float = 0, high: Float = 0
        let side: SIMD3<Float>
        /// Per row of the back: its left and right ends, and how far each moves.
        var ends = [SIMD2<Float>](repeating: .zero, count: rows), moves = [SIMD2<Float>](repeating: .zero, count: rows)

        init(_ a: Shape, _ b: Shape, _ pose: Pose, origin: SIMD3<Float>, side: SIMD3<Float>) {
            self.side = side
            let step = a.grid.cell / 4, mid = simd_dot(a.centre, side), far = simd_length(a.size) * 0.6, limit = 0.06 * a.size.max()
            let us = Array(stride(from: mid - far, through: mid + far, by: step))
            func ends(_ z: Float, _ inside: (SIMD3<Float>) -> Bool) -> SIMD2<Float>? {
                func at(_ u: Float) -> Bool { inside(origin + side * u + SIMD3(0, 0, z)) }
                guard let l = us.first(where: at), let r = us.last(where: at) else { return nil }
                return SIMD2(l, r)
            }
            func inA(_ p: SIMD3<Float>) -> Bool { a.at(p) > 0.5 }
            func inB(_ p: SIMD3<Float>) -> Bool { b.at(pose.undo(p)) > 0.5 }
            func range(_ inside: (SIMD3<Float>) -> Bool) -> (Float, Float)? {
                let zs = Array(stride(from: a.lo.z - 2 * limit, through: a.hi.z + 2 * limit, by: step))
                guard let l = zs.first(where: { ends($0, inside) != nil }), let h = zs.last(where: { ends($0, inside) != nil }), h > l else { return nil }
                return (l, h)
            }
            guard let ra = range(inA), let rb = range(inB) else { return }
            bottom = rb.0; height = rb.1 - rb.0
            low = min(limit, max(-limit, ra.0 - rb.0)); high = min(limit, max(-limit, ra.1 - rb.1))
            var known = [Bool](repeating: false, count: Self.rows)
            for i in 0..<Self.rows {
                let t = (Float(i) + 0.5) / Float(Self.rows), z = bottom + t * height
                guard let eb = ends(z, inB), let ea = ends(z + low + t * (high - low), inA) else { continue }
                self.ends[i] = eb; known[i] = true
                moves[i] = simd_clamp(ea - eb, SIMD2(repeating: -limit), SIMD2(repeating: limit))
            }
            let raw = moves
            for i in 0..<Self.rows {
                var sum = SIMD2<Float>.zero, total: Float = 0
                for o in -2...2 where i + o >= 0 && i + o < Self.rows && known[i + o] { let w = Float(3 - abs(o)); sum += w * raw[i + o]; total += w }
                moves[i] = total > 0 ? sum / total : .zero
            }
        }

        func shift(at p: SIMD3<Float>) -> SIMD3<Float> {
            let t = min(1, max(0, (p.z - bottom) / height)), r = min(Float(Self.rows) - 1, max(0, t * Float(Self.rows) - 0.5))
            let i = Int(r), j = min(Self.rows - 1, i + 1), f = r - Float(i)
            let e = ends[i] * (1 - f) + ends[j] * f, m = moves[i] * (1 - f) + moves[j] * f
            let width = e.y - e.x, s = width > 1e-4 ? min(1, max(0, (simd_dot(p, side) - e.x) / width)) : 0.5
            return side * (m.x * (1 - s) + m.y * s) + SIMD3(0, 0, low + t * (high - low))
        }
    }

    /// The colours of both generations along the seam, by sector around the outline (seen from the front camera).
    struct Outline {
        static let sectors = 48
        /// Front over back, all around.
        var gain = SIMD3<Float>(repeating: 1)
        /// Per sector, log(front / (back · gain)), the same for the three channels.
        var log = [SIMD3<Float>](repeating: .zero, count: sectors)
        let centre: SIMD3<Float>, side: SIMD3<Float>

        init(front: GaussianCloud, _ a: Shape, back: GaussianCloud, _ b: Shape, _ pose: Pose, n: SIMD3<Float>, side: SIMD3<Float>,
             at: Float, width: Float) {
            centre = a.centre; self.side = side
            // each generation as a viewer sees it, looking straight at the outline: the Gaussians under the surface
            // are darker and must not count
            func seen(_ cloud: GaussianCloud, _ shape: Shape, _ away: Float, _ toOwn: @Sendable @escaping (SIMD3<Float>) -> SIMD3<Float>) -> [SIMD4<Float>] {
                let ray = SplatRayColor(cloud), far = simd_length(shape.size) / 2, centre = centre
                return EdgeAwareSmoothing.parallelMap(Self.sectors) { s in
                    let scratch = SplatRayColor.Scratch(ray)
                    let t = ((Float(s) + 0.5) / Float(Self.sectors) - 0.5) * 2 * .pi, d = side * cos(t) + SIMD3(0, 0, sin(t))
                    var sum = SIMD4<Float>.zero
                    for k in 0...4 {
                        let c = centre + n * (at + away * Float(k) / 4 * width - simd_dot(centre, n))
                        let steps = stride(from: 1.5 * far, to: 0, by: -shape.grid.cell / 2)
                        guard let r = steps.first(where: { shape.at(toOwn(c + d * $0)) > 0.5 }) else { continue }
                        let p = toOwn(c + d * r), normal = simd_normalize(p - toOwn(c))
                        let hit = ray.seen(at: SplatMesh.yUp(p), normal: SplatMesh.yUp(normal), out: 0.2 * far, inside: 0.2 * far, scratch: scratch)
                        if hit.alpha > 0.3 { sum += SIMD4(hit.color, 1) }
                    }
                    return sum
                }
            }
            let f = seen(front, a, 1) { $0 }, k = seen(back, b, -1) { pose.undo($0) }
            let both = (0..<Self.sectors).filter { f[$0].w > 0 && k[$0].w > 0 }
            guard !both.isEmpty else { return }
            func mean(_ v: SIMD4<Float>) -> SIMD3<Float> { simd_max(SIMD3(v.x, v.y, v.z) / v.w, SIMD3(repeating: 0.02)) }
            gain = simd_clamp(both.reduce(.zero) { $0 + mean(f[$1]) } / both.reduce(.zero) { $0 + mean(k[$1]) },
                              SIMD3(repeating: 0.6), SIMD3(repeating: 1.6))
            for s in both {
                // brightness only: a hue that differs between two sectors is texture, not lighting
                let luma = SIMD3<Float>(0.2126, 0.7152, 0.0722)
                let q = simd_dot(mean(f[s]), luma) / simd_dot(mean(k[s]) * gain, luma)
                log[s] = SIMD3(repeating: min(0.7, max(-0.7, Foundation.log(q))))
            }
            let raw = log, n = Self.sectors
            // over ~45 degrees: one sector's texture (a claw, a feather) must not tint the whole slice
            for s in 0..<n {
                var sum = SIMD3<Float>.zero, total: Float = 0
                for o in -6...6 { let w = Float(7 - abs(o)); sum += w * raw[(s + o + n) % n]; total += w }
                log[s] = sum / total
            }
        }

        static func angle(_ p: SIMD3<Float>, _ centre: SIMD3<Float>, _ side: SIMD3<Float>) -> Float {
            let d = p - centre
            return min(Float(sectors) - 1e-3, max(0, (atan2(d.z, simd_dot(d, side)) / (2 * .pi) + 0.5) * Float(sectors)))
        }

        func logRatio(_ p: SIMD3<Float>) -> SIMD3<Float> {
            Self.around(log, Self.angle(p, centre, side))
        }

        /// `values` (one per sector, at its middle) at a sector coordinate, linear and circular.
        static func around<T: BlurValue>(_ values: [T], _ angle: Float) -> T {
            let a = angle - 0.5 + Float(sectors), k = Int(a), t = a - Float(k)
            return values[k % sectors].scaled(1 - t) + values[(k + 1) % sectors].scaled(t)
        }
    }
}

extension GaussianCloud {
    @inline(__always) func position(_ i: Int) -> SIMD3<Float> { SIMD3(xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]) }
}
