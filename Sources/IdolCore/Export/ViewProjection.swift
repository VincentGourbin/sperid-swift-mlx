// ViewProjection.swift - colour the parts the model only guessed (the back, in single view) from an extra picture
// of the object, such as a back view made by an image model from the input image
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// An extra picture of the object and where its camera stands. Orthographic, like Idol's input camera: an image
/// model asked to turn the object keeps the framing, not a perspective.
public struct ExtraView: Sendable {
    public var image: RGBAImage
    /// Camera direction, object frame (z-up): from the object towards the camera, as `CameraPose`.
    public var yaw: Float
    public var pitch: Float

    public init(image: RGBAImage, yaw: Float, pitch: Float) {
        self.image = image
        self.yaw = yaw
        self.pitch = pitch
    }

    /// The input camera turned half a turn around the vertical, same height: the back view.
    public static func back(of camera: (yaw: Float, pitch: Float), image: RGBAImage) -> ExtraView {
        ExtraView(image: image, yaw: camera.yaw + .pi, pitch: camera.pitch)
    }

    /// Camera direction in the export frame (y-up), as `SplatRenderer.inputDirection`.
    static func direction(yaw: Float, pitch: Float) -> SIMD3<Float> {
        let d = SIMD3<Float>(sin(yaw) * cos(pitch), cos(yaw) * cos(pitch), sin(pitch))
        return SIMD3(d.x, d.z, -d.y)
    }
}

/// One extra view, registered on a dense mesh: projection, mask, colour gain.
public struct ViewProjector: Sendable {
    let d: SIMD3<Float>, r: SIMD3<Float>, u: SIMD3<Float>
    /// image pixel = (cx + s · p·r, cy − s · p·u)
    let s: Float, cx: Float, cy: Float
    let width: Int, height: Int
    let rgb: [SIMD3<Float>]
    /// 1 well inside the object's silhouette, 0 outside, ramp over a few pixels at its edge.
    let inside: [Float]
    public internal(set) var gain = SIMD3<Float>(repeating: 1)
    var ceiling: Float = 1
    /// Silhouette agreement after registration (intersection over union, 0-1).
    public internal(set) var iou: Float = 0

    func pixel(_ p: SIMD3<Float>) -> SIMD2<Float> { SIMD2(cx + s * simd_dot(p, r), cy - s * simd_dot(p, u)) }

    /// The picture's colour at `p` (export frame), and how much to trust it there: the surface faces the camera,
    /// lies well inside the silhouette, and nothing of `bvh` hides it.
    func sample(_ p: SIMD3<Float>, normal n: SIMD3<Float>, bvh: MeshBVH, epsilon: Float) -> (color: SIMD3<Float>, weight: Float) {
        let facing = min(1, max(0, (simd_dot(n, d) - 0.15) / 0.35))
        guard facing > 0 else { return (.zero, 0) }
        let q = pixel(p)
        let x = Int(q.x), y = Int(q.y)
        guard x >= 0, y >= 0, x < width, y < height else { return (.zero, 0) }
        let k = y * width + x
        guard inside[k] > 0 else { return (.zero, 0) }
        if bvh.raycast(p + n * epsilon + d * epsilon, d, maxDistance: .infinity) != nil { return (.zero, 0) }
        var c = rgb[k] * gain
        let l = simd_dot(c, SIMD3(0.299, 0.587, 0.114))
        if l > ceiling { c *= ceiling / l }      // the picture's specular highlights are light, not glaze
        return (simd_clamp(c, .zero, SIMD3(repeating: 1)), facing * inside[k])
    }
}

public enum ViewProjection {
    /// Registers each view on the dense mesh (silhouette fit) and matches its colours to the mesh's where the
    /// model saw the surface (`haze` low).
    public static func prepare(_ views: [ExtraView], dense: PolyMesh, cloud: GaussianCloud) -> [ViewProjector] {
        guard !views.isEmpty, !dense.positions.isEmpty else { return [] }
        let haze = HazeField(cloud)
        var mesh = dense
        if mesh.normals.count != mesh.positions.count { mesh.computeNormals() }
        let bvh = mesh.bvh()
        let (lo, hi) = mesh.bounds
        let eps = 0.002 * simd_length(hi - lo)
        let tris = mesh.triangulated().triangles
        return views.compactMap { view in
            guard var pj = register(view, positions: mesh.positions, triangles: tris) else { return nil }
            // colour gain: mesh colour / picture colour over confident, visible, facing vertices
            var sm = SIMD3<Float>.zero, sp = SIMD3<Float>.zero, n: Float = 0
            for (i, p) in mesh.positions.enumerated() where i % 3 == 0 && !mesh.colors.isEmpty {
                guard haze.weight(export: p) < 0.1 else { continue }
                let (c, w) = pj.sample(p, normal: mesh.normals[i], bvh: bvh, epsilon: eps)
                guard w > 0.6 else { continue }
                sm += mesh.colors[i]; sp += c; n += 1
            }
            if n >= 100 { pj.gain = sm / simd_max(sp, SIMD3(repeating: 1e-3)) }
            // highlight ceiling: the picture's own glaze level (70th percentile of its object pixels, after the gain)
            // plus a little; specular streaks above it are dimmed, the shading of folds below it kept
            var pix: [Float] = []
            for k in stride(from: 0, to: pj.rgb.count, by: 7) where pj.inside[k] > 0 {
                pix.append(simd_dot(pj.rgb[k] * pj.gain, SIMD3(0.299, 0.587, 0.114)))
            }
            if !pix.isEmpty { pix.sort(); pj.ceiling = 1.1 * pix[Int(0.7 * Float(pix.count - 1))] }
            return pj
        }
    }

    /// Blends the views into `color` at `p`: weight = trust in the picture × haze (what the model did not see).
    static func blend(_ color: SIMD3<Float>, at p: SIMD3<Float>, normal n: SIMD3<Float>, views: [ViewProjector], haze: HazeField,
                      bvh: MeshBVH, epsilon: Float) -> SIMD3<Float> {
        guard !views.isEmpty else { return color }
        let h = haze.weight(export: p)
        guard h > 0 else { return color }
        var best: (SIMD3<Float>, Float) = (.zero, 0)
        for v in views {
            let s = v.sample(p, normal: n, bvh: bvh, epsilon: epsilon)
            if s.weight > best.1 { best = s }
        }
        let w = best.1 * h
        return color * (1 - w) + best.0 * w
    }

    /// Vertex colours of a dense mesh (GLB, OBJ, `--lowpoly 0`).
    public static func apply(_ views: [ViewProjector], to mesh: inout PolyMesh, cloud: GaussianCloud) {
        guard !views.isEmpty, !mesh.colors.isEmpty else { return }
        if mesh.normals.count != mesh.positions.count { mesh.computeNormals() }
        let haze = HazeField(cloud)
        let bvh = mesh.bvh()
        let (lo, hi) = mesh.bounds
        let eps = 0.002 * simd_length(hi - lo)
        let p = mesh.positions, nrm = mesh.normals
        mesh.colors.withUnsafeMutableBufferPointer { buf in
            DispatchQueue.concurrentPerform(iterations: 64) { chunk in
                for i in stride(from: chunk, to: p.count, by: 64) {
                    buf[i] = blend(buf[i], at: p[i], normal: nrm[i], views: views, haze: haze, bvh: bvh, epsilon: eps)
                }
            }
        }
    }

    // MARK: - registration

    /// The object's pixels: the alpha channel when the picture has one, else everything that differs from the
    /// colour of its border (a plain studio background), largest piece, holes filled.
    static func mask(_ img: RGBAImage) -> [Bool] {
        let w = img.width, h = img.height
        var m = [Bool](repeating: false, count: w * h)
        if img.hasRealAlpha {
            for i in 0..<w * h { m[i] = img.pixels[4 * i + 3] > 127 }
        } else {
            var border: [SIMD3<Float>] = []
            for x in 0..<w { border.append(rgb(img, x, 0)); border.append(rgb(img, x, h - 1)) }
            for y in 0..<h { border.append(rgb(img, 0, y)); border.append(rgb(img, w - 1, y)) }
            let bg = SIMD3((0..<3).map { c -> Float in let v = border.map { $0[c] }.sorted(); return v[v.count / 2] })
            for y in 0..<h { for x in 0..<w { m[y * w + x] = simd_reduce_max(simd_abs(rgb(img, x, y) - bg)) > 0.08 } }
            m = open(m, w, h)
        }
        return fillHoles(largest(m, w, h), w, h)
    }

    static func rgb(_ img: RGBAImage, _ x: Int, _ y: Int) -> SIMD3<Float> {
        let k = 4 * (y * img.width + x)
        return SIMD3(Float(img.pixels[k]), Float(img.pixels[k + 1]), Float(img.pixels[k + 2])) / 255
    }

    /// Silhouette of the mesh seen from the view, fitted on the picture's: bounding boxes, then a small search
    /// on scale and shift for the best overlap.
    static func register(_ view: ExtraView, positions: [SIMD3<Float>], triangles: [SIMD3<Int32>]) -> ViewProjector? {
        let img = view.image
        let w = img.width, h = img.height
        let target = mask(img)
        guard let tb = bbox(target, w, h) else { return nil }
        let d = ExtraView.direction(yaw: view.yaw, pitch: view.pitch)
        let r = simd_normalize(simd_cross(SIMD3(0, 1, 0), d)), u = simd_cross(d, r)
        let pu = positions.map { simd_dot($0, r) }, pv = positions.map { simd_dot($0, u) }
        guard let ulo = pu.min(), let uhi = pu.max(), let vlo = pv.min(), let vhi = pv.max(), vhi > vlo else { return nil }
        let s0 = Float(tb.y1 - tb.y0) / (vhi - vlo)
        let cx0 = Float(tb.x0 + tb.x1) / 2 - s0 * (ulo + uhi) / 2, cy0 = Float(tb.y0 + tb.y1) / 2 + s0 * (vlo + vhi) / 2
        // overlap at a coarse resolution
        let k = max(1, max(w, h) / 256), cw = w / k, ch = h / k
        var small = [Bool](repeating: false, count: cw * ch)
        for y in 0..<ch { for x in 0..<cw { small[y * cw + x] = target[(y * k + k / 2) * w + x * k + k / 2] } }
        func overlap(_ s: Float, _ cx: Float, _ cy: Float) -> Float {
            let m = rasterize(triangles, pu, pv, s: s / Float(k), cx: cx / Float(k), cy: cy / Float(k), w: cw, h: ch)
            var i = 0, un = 0
            for j in 0..<m.count { if m[j] && small[j] { i += 1 }; if m[j] || small[j] { un += 1 } }
            return Float(i) / Float(max(un, 1))
        }
        var best = (overlap(s0, cx0, cy0), s0, cx0, cy0)
        let span = Float(tb.y1 - tb.y0)
        for step in [0.04, 0.015] as [Float] {
            let base = best
            for ds in [-1, 0, 1] as [Float] { for dx in [-1, 0, 1] as [Float] { for dy in [-1, 0, 1] as [Float] {
                let s = base.1 * (1 + ds * step), cx = base.2 + dx * step * span, cy = base.3 + dy * step * span
                let o = overlap(s, cx, cy)
                if o > best.0 { best = (o, s, cx, cy) }
            } } }
        }
        // trust ramp: 0 at the silhouette's edge, 1 from 1.5 % of its height inside (no background bleeds in)
        let ramp = max(2, Int(0.015 * span))
        let inside = distanceInside(target, w, h, cap: ramp).map { Float($0) / Float(ramp) }
        var colors = [SIMD3<Float>](repeating: .zero, count: w * h)
        for y in 0..<h { for x in 0..<w { colors[y * w + x] = rgb(img, x, y) } }
        var pj = ViewProjector(d: d, r: r, u: u, s: best.1, cx: best.2, cy: best.3, width: w, height: h, rgb: colors, inside: inside)
        pj.iou = best.0
        return pj
    }

    /// The input camera, refined: Idol's predicted yaw can be off by ~10°; the mesh's colours seen from the
    /// candidate camera are compared with the input picture (after the same silhouette fit).
    public static func refineCamera(yaw: Float, pitch: Float, input: RGBAImage, dense: PolyMesh) -> (yaw: Float, pitch: Float) {
        guard !dense.colors.isEmpty else { return (yaw, pitch) }
        let tris = dense.triangulated().triangles
        let w = input.width, h = input.height
        let target = mask(input)
        guard let tb = bbox(target, w, h) else { return (yaw, pitch) }
        let n = 128, k = Float(max(w, h)) / Float(n)
        func error(_ y: Float, _ p: Float) -> Float {
            let d = ExtraView.direction(yaw: y, pitch: p)
            let r = simd_normalize(simd_cross(SIMD3(0, 1, 0), d)), u = simd_cross(d, r)
            let pu = dense.positions.map { simd_dot($0, r) }, pv = dense.positions.map { simd_dot($0, u) }
            guard let ulo = pu.min(), let uhi = pu.max(), let vlo = pv.min(), let vhi = pv.max(), vhi > vlo else { return .infinity }
            let s = Float(tb.y1 - tb.y0) / (vhi - vlo)
            let cx = Float(tb.x0 + tb.x1) / 2 - s * (ulo + uhi) / 2, cy = Float(tb.y0 + tb.y1) / 2 + s * (vlo + vhi) / 2
            // z-buffered vertex colours (triangle centre colour) at n × n
            var depth = [Float](repeating: -.infinity, count: n * n), col = [SIMD3<Float>](repeating: .zero, count: n * n)
            let dz = dense.positions.map { simd_dot($0, d) }
            for t in tris {
                let a = Int(t.x), b = Int(t.y), c = Int(t.z)
                let x = (cx + s * (pu[a] + pu[b] + pu[c]) / 3) / k, yy = (cy - s * (pv[a] + pv[b] + pv[c]) / 3) / k
                let xi = Int(x), yi = Int(yy)
                guard xi >= 0, yi >= 0, xi < n, yi < n else { continue }
                let z = (dz[a] + dz[b] + dz[c]) / 3
                if z > depth[yi * n + xi] { depth[yi * n + xi] = z; col[yi * n + xi] = (dense.colors[a] + dense.colors[b] + dense.colors[c]) / 3 }
            }
            var e: Float = 0, m: Float = 0
            for j in 0..<(n * n) where depth[j] > -.infinity {
                let px = min(w - 1, Int((Float(j % n) + 0.5) * k)), py = min(h - 1, Int((Float(j / n) + 0.5) * k))
                guard target[py * w + px] else { continue }
                e += simd_reduce_add(simd_abs(col[j] - rgb(input, px, py))); m += 1
            }
            return m > 0 ? e / m : .infinity
        }
        var best = (error(yaw, pitch), yaw, pitch)
        for (span, step) in [(Float(0.4), Float(0.1)), (0.1, 0.025)] {
            let base = best
            var dy = -span
            while dy <= span + 1e-4 {
                for dp in [-step, 0, step] {
                    let e = error(base.1 + dy, base.2 + dp)
                    if e < best.0 { best = (e, base.1 + dy, base.2 + dp) }
                }
                dy += step
            }
        }
        return (best.1, best.2)
    }

    // MARK: - small image tools

    static func rasterize(_ tris: [SIMD3<Int32>], _ pu: [Float], _ pv: [Float], s: Float, cx: Float, cy: Float, w: Int, h: Int) -> [Bool] {
        var m = [Bool](repeating: false, count: w * h)
        for t in tris {
            let a = SIMD2(cx + s * pu[Int(t.x)], cy - s * pv[Int(t.x)])
            let b = SIMD2(cx + s * pu[Int(t.y)], cy - s * pv[Int(t.y)])
            let c = SIMD2(cx + s * pu[Int(t.z)], cy - s * pv[Int(t.z)])
            let area = (b - a).x * (c - a).y - (b - a).y * (c - a).x
            guard abs(area) > 1e-9 else { continue }
            let x0 = max(0, Int(min(a.x, b.x, c.x))), x1 = min(w - 1, Int(max(a.x, b.x, c.x)))
            let y0 = max(0, Int(min(a.y, b.y, c.y))), y1 = min(h - 1, Int(max(a.y, b.y, c.y)))
            guard x0 <= x1, y0 <= y1 else { continue }
            for y in y0...y1 { for x in x0...x1 {
                let p = SIMD2(Float(x) + 0.5, Float(y) + 0.5)
                func e(_ i: SIMD2<Float>, _ j: SIMD2<Float>) -> Float { ((j - i).x * (p - i).y - (j - i).y * (p - i).x) / area }
                if e(b, c) >= 0, e(c, a) >= 0, e(a, b) >= 0 { m[y * w + x] = true }
            } }
        }
        return m
    }

    static func bbox(_ m: [Bool], _ w: Int, _ h: Int) -> (x0: Int, x1: Int, y0: Int, y1: Int)? {
        var x0 = w, x1 = -1, y0 = h, y1 = -1
        for y in 0..<h { for x in 0..<w where m[y * w + x] { x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y) } }
        return x1 > x0 && y1 > y0 ? (x0, x1, y0, y1) : nil
    }

    /// Chessboard distance to the nearest outside pixel, capped.
    static func distanceInside(_ m: [Bool], _ w: Int, _ h: Int, cap: Int) -> [Int] {
        var d = m.map { $0 ? cap : 0 }
        for _ in 0..<cap {
            var changed = false
            var next = d
            for y in 0..<h { for x in 0..<w where d[y * w + x] > 0 {
                var lo = d[y * w + x]
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let xx = x + dx, yy = y + dy
                    let v = (xx < 0 || yy < 0 || xx >= w || yy >= h) ? 0 : d[yy * w + xx]
                    lo = min(lo, v + 1)
                }
                if lo < d[y * w + x] { next[y * w + x] = lo; changed = true }
            } }
            d = next
            if !changed { break }
        }
        return d
    }

    /// Erosion then dilation, 2 pixels (specks of background noise go).
    static func open(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
        func pass(_ a: [Bool], _ keep: Bool) -> [Bool] {
            var out = a
            for y in 0..<h { for x in 0..<w {
                var all = true
                for dy in -2...2 { for dx in -2...2 {
                    let xx = min(w - 1, max(0, x + dx)), yy = min(h - 1, max(0, y + dy))
                    if a[yy * w + xx] != keep { all = false }
                } }
                out[y * w + x] = all ? keep : !keep
            } }
            return out
        }
        return pass(pass(m, true), false)
    }

    static func largest(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
        var label = [Int32](repeating: -1, count: w * h)
        var sizes: [Int] = []
        for s in 0..<(w * h) where m[s] && label[s] < 0 {
            let id = Int32(sizes.count)
            var stack = [s], n = 0
            label[s] = id
            while let k = stack.popLast() {
                n += 1
                let x = k % w, y = k / w
                for (xx, yy) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] where xx >= 0 && yy >= 0 && xx < w && yy < h {
                    let j = yy * w + xx
                    if m[j] && label[j] < 0 { label[j] = id; stack.append(j) }
                }
            }
            sizes.append(n)
        }
        guard let top = sizes.indices.max(by: { sizes[$0] < sizes[$1] }) else { return m }
        return label.map { $0 == Int32(top) }
    }

    static func fillHoles(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
        var outside = [Bool](repeating: false, count: w * h)
        var stack: [Int] = []
        for x in 0..<w { for y in [0, h - 1] where !m[y * w + x] { stack.append(y * w + x) } }
        for y in 0..<h { for x in [0, w - 1] where !m[y * w + x] { stack.append(y * w + x) } }
        for s in stack { outside[s] = true }
        while let k = stack.popLast() {
            let x = k % w, y = k / w
            for (xx, yy) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] where xx >= 0 && yy >= 0 && xx < w && yy < h {
                let j = yy * w + xx
                if !m[j] && !outside[j] { outside[j] = true; stack.append(j) }
            }
        }
        return outside.map { !$0 }
    }
}

// MARK: - back view, end to end

/// A picture of the object's back for the mesh exports (`IdolResult.writeUSDZ(…backView:)`, `idol export
/// --back-view`): same object and framing as the input picture, plain background or transparent — e.g. an image
/// model asked to turn the input picture half a turn.
public struct BackView: Sendable {
    public var image: RGBAImage
    /// The camera Idol predicted for the input picture (`IdolResult.camera`, `<name>_camera.json`).
    public var camera: CameraPose
    /// The input picture (`IdolResult.preprocessed`, `<name>_input.png`): refines the predicted camera, which
    /// can be off by ~10°. Without it the predicted camera is used as is.
    public var input: RGBAImage?

    public init(image: RGBAImage, camera: CameraPose, input: RGBAImage? = nil) {
        self.image = image
        self.camera = camera
        self.input = input
    }
}

/// What the back view registration found. Below 0.8 of silhouette overlap the picture is probably not the same
/// object or framing; the colours are still blended, check the result.
public struct BackViewReport: Sendable, CustomStringConvertible {
    /// Radians: the camera Idol predicted, then the one refined on the input picture (equal without one).
    public let predictedYaw: Float, predictedPitch: Float
    public let yaw: Float, pitch: Float
    /// Silhouette agreement after registration (intersection over union, 0-1).
    public let overlap: Float
    /// Colour gain applied to the picture to match the sides the model saw.
    public let gain: SIMD3<Float>
    public var isReliable: Bool { overlap >= 0.8 }

    public var description: String {
        String(format: "camera yaw %.1f° → %.1f°, pitch %.1f° → %.1f°; silhouette overlap %.2f; colour gain (%.2f, %.2f, %.2f)",
               predictedYaw * 180 / .pi, yaw * 180 / .pi, predictedPitch * 180 / .pi, pitch * 180 / .pi, overlap, gain.x, gain.y, gain.z)
    }
}

extension ViewProjection {
    /// The back view registered on `dense`: camera refined on the input picture when given, turned half a turn,
    /// silhouette fit, colour gain. Nil when the picture holds no object.
    public static func prepare(_ back: BackView, dense: PolyMesh, cloud: GaussianCloud) -> (views: [ViewProjector], report: BackViewReport)? {
        let predicted = (yaw: Float(back.camera.yaw), pitch: Float(back.camera.pitch))
        var cam = predicted
        if let input = back.input { cam = refineCamera(yaw: cam.yaw, pitch: cam.pitch, input: input, dense: dense) }
        let views = prepare([.back(of: cam, image: back.image)], dense: dense, cloud: cloud)
        guard let v = views.first else { return nil }
        return (views, BackViewReport(predictedYaw: predicted.yaw, predictedPitch: predicted.pitch, yaw: cam.yaw, pitch: cam.pitch,
                                      overlap: v.iou, gain: v.gain))
    }
}
