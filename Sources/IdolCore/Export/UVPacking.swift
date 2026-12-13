// UVPacking.swift - chart packing: skyline over the charts' real bottom and top profiles, four rotations
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

enum UVPacking {
    struct Shape {
        /// Triangles (three points each) in metres, lower corner of the chart's box at the origin.
        var triangles: [SIMD2<Float>]
        var extent: SIMD2<Float>
    }
    struct Place { var offset: SIMD2<Float>; var rotation: Int }

    /// Rotation by `rotation` quarter turns inside the chart's box (stays in the positive quadrant).
    @inline(__always) static func transform(_ p: SIMD2<Float>, extent e: SIMD2<Float>, rotation: Int) -> SIMD2<Float> {
        switch rotation & 3 {
        case 1: return SIMD2(e.y - p.y, p.x)
        case 2: return SIMD2(e.x - p.x, e.y - p.y)
        case 3: return SIMD2(p.y, e.x - p.x)
        default: return p
        }
    }

    /// The largest scale (texels per metre) at which every chart fits, and where each goes.
    static func pack(_ shapes: [Shape], size: Int, margin: Float, block: Int = 2) -> (scale: Float, places: [Place])? {
        var area: Float = 0
        for s in shapes { area += s.extent.x * s.extent.y }
        var hi = Float(size) / max(area.squareRoot(), 1e-9) * 1.2, lo = hi * 0.25
        var best = attempt(shapes, scale: lo, size: size, margin: margin, block: block)
        while best == nil && lo > 1e-6 { hi = lo; lo *= 0.5; best = attempt(shapes, scale: lo, size: size, margin: margin, block: block) }
        guard best != nil else { return nil }
        for _ in 0..<10 {
            let mid = (lo + hi) / 2
            if let p = attempt(shapes, scale: mid, size: size, margin: margin, block: block) { best = p; lo = mid } else { hi = mid }
        }
        return (lo, best!)
    }

    /// Occupied blocks of a chart (every block within `margin` texels of a triangle), as per-column bottom/top rows.
    static func profile(_ s: Shape, rotation: Int, scale: Float, margin: Float, block: Int) -> (bottom: [Int32], top: [Int32]) {
        let e = rotation & 1 == 1 ? SIMD2(s.extent.y, s.extent.x) : s.extent
        let bf = Float(block)
        let cols = Int(((e.x * scale + 2 * margin) / bf).rounded(.up)) + 1
        var bottom = [Int32](repeating: .max, count: cols), top = [Int32](repeating: -1, count: cols)
        var k = 0
        while k + 2 < s.triangles.count {
            let a = transform(s.triangles[k], extent: s.extent, rotation: rotation) * scale + margin
            let b = transform(s.triangles[k + 1], extent: s.extent, rotation: rotation) * scale + margin
            let c = transform(s.triangles[k + 2], extent: s.extent, rotation: rotation) * scale + margin
            k += 3
            let tlo = simd_min(a, simd_min(b, c)) - margin, thi = simd_max(a, simd_max(b, c)) + margin
            for bx in max(0, Int(tlo.x / bf))...min(cols - 1, Int(thi.x / bf)) {
                // rows of this column touched by the triangle grown by the margin: clip the triangle to the column
                let x0 = Float(bx) * bf - margin, x1 = Float(bx + 1) * bf + margin
                var ylo = Float.infinity, yhi = -Float.infinity
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    // the edge's part inside [x0, x1]
                    let (u, v) = p.x <= q.x ? (p, q) : (q, p)
                    let s0 = max(u.x, x0), s1 = min(v.x, x1)
                    guard s0 <= s1 else { continue }
                    let d = v.x - u.x
                    let y0 = d > 1e-9 ? u.y + (s0 - u.x) / d * (v.y - u.y) : min(u.y, v.y)
                    let y1 = d > 1e-9 ? u.y + (s1 - u.x) / d * (v.y - u.y) : max(u.y, v.y)
                    ylo = min(ylo, y0, y1); yhi = max(yhi, y0, y1)
                }
                guard ylo <= yhi else { continue }
                bottom[bx] = min(bottom[bx], Int32(max(0, (ylo - margin) / bf)))
                top[bx] = max(top[bx], Int32((yhi + margin) / bf) + 1)
            }
        }
        return (bottom, top)
    }

    static func attempt(_ shapes: [Shape], scale: Float, size: Int, margin: Float, block: Int) -> [Place]? {
        let cols = size / block, rows = Int32(size / block)
        var sky = [Int32](repeating: 0, count: cols)
        var places = [Place](repeating: Place(offset: .zero, rotation: 0), count: shapes.count)
        let order = shapes.indices.sorted { shapes[$0].extent.x * shapes[$0].extent.y > shapes[$1].extent.x * shapes[$1].extent.y }
        for i in order {
            var best: (score: Int32, y: Int32, x: Int, rot: Int, top: [Int32])? = nil
            for rot in 0..<4 {
                let (bottom, top) = profile(shapes[i], rotation: rot, scale: scale, margin: margin, block: block)
                let w = bottom.count
                guard w <= cols else { continue }
                let used = (0..<w).filter { top[$0] >= 0 }
                guard !used.isEmpty else { continue }
                for x in 0...(cols - w) {
                    var y: Int32 = 0
                    for c in used { y = max(y, sky[x + c] - bottom[c]) }
                    var reach: Int32 = 0
                    for c in used { reach = max(reach, y + top[c]) }
                    guard reach <= rows else { continue }
                    if best == nil || reach < best!.score || (reach == best!.score && y < best!.y) { best = (reach, y, x, rot, top) }
                }
            }
            guard let b = best else { return nil }
            for (c, t) in b.top.enumerated() where t >= 0 { sky[b.x + c] = max(sky[b.x + c], b.y + t) }
            places[i] = Place(offset: SIMD2(Float(b.x * block), Float(Int(b.y) * block)) + margin, rotation: b.rot)
        }
        return places
    }
}
