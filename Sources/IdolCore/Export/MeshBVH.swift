// MeshBVH.swift - bounding-volume hierarchy over a triangle mesh: first ray hit, closest point, box overlap
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// A static BVH (median split on the longest axis, ≤ 4 triangles per leaf). Thread-safe for queries.
public struct MeshBVH: Sendable {
    public struct Hit: Sendable {
        public var distance: Float
        public var triangle: Int
        /// Barycentric weights of the triangle's three corners.
        public var bary: SIMD3<Float>
        public var point: SIMD3<Float>
    }

    struct Node {
        var lo: SIMD3<Float>, hi: SIMD3<Float>
        /// Leaf: first triangle in `order`, count > 0. Inner: `start` = right child (left = self + 1), count = 0.
        var start: Int32, count: Int32
    }

    public let positions: [SIMD3<Float>]
    public let triangles: [SIMD3<Int32>]
    var nodes: [Node] = []
    var order: [Int32] = []

    public init(positions: [SIMD3<Float>], triangles: [SIMD3<Int32>]) {
        self.positions = positions
        self.triangles = triangles
        guard !triangles.isEmpty else { return }
        var lo = [SIMD3<Float>](), hi = [SIMD3<Float>](), mid = [SIMD3<Float>]()
        lo.reserveCapacity(triangles.count); hi.reserveCapacity(triangles.count); mid.reserveCapacity(triangles.count)
        for t in triangles {
            let a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
            let l = simd_min(a, simd_min(b, c)), h = simd_max(a, simd_max(b, c))
            lo.append(l); hi.append(h); mid.append((l + h) / 2)
        }
        order = Array(0..<Int32(triangles.count))
        nodes.reserveCapacity(2 * triangles.count / 3 + 1)
        build(0, triangles.count, lo, hi, mid)
    }

    private mutating func build(_ s: Int, _ e: Int, _ lo: [SIMD3<Float>], _ hi: [SIMD3<Float>], _ mid: [SIMD3<Float>]) {
        var l = SIMD3<Float>(repeating: .infinity), h = -l, cl = l, ch = -l
        for i in s..<e {
            let t = Int(order[i])
            l = simd_min(l, lo[t]); h = simd_max(h, hi[t]); cl = simd_min(cl, mid[t]); ch = simd_max(ch, mid[t])
        }
        let me = nodes.count
        nodes.append(Node(lo: l, hi: h, start: Int32(s), count: Int32(e - s)))
        let extent = ch - cl
        guard e - s > 4, extent.max() > 0 else { return }
        let axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2)
        let m = (s + e) / 2
        order.withUnsafeMutableBufferPointer { buf in
            // nth_element by centroid along the axis (sort is fine: O(n log² n) overall)
            var slice = UnsafeMutableBufferPointer(rebasing: buf[s..<e])
            slice.sort { mid[Int($0)][axis] < mid[Int($1)][axis] }
        }
        build(s, m, lo, hi, mid)
        nodes[me].start = Int32(nodes.count)
        nodes[me].count = 0
        build(m, e, lo, hi, mid)
    }

    @inline(__always) static func slab(_ o: SIMD3<Float>, _ inv: SIMD3<Float>, _ lo: SIMD3<Float>, _ hi: SIMD3<Float>, _ tMax: Float) -> Float? {
        let t0 = (lo - o) * inv, t1 = (hi - o) * inv
        let tn = simd_min(t0, t1).max(), tf = simd_max(t0, t1).min()
        return tn <= tf && tf >= 0 && tn <= tMax ? max(tn, 0) : nil
    }

    /// First triangle hit by the ray `origin + t·direction`, 0 ≤ t ≤ `maxDistance` (direction need not be unit;
    /// `distance` is in units of t). Both faces count.
    public func raycast(_ origin: SIMD3<Float>, _ direction: SIMD3<Float>, maxDistance: Float = .infinity) -> Hit? {
        guard !nodes.isEmpty else { return nil }
        let inv = SIMD3<Float>(1 / direction.x, 1 / direction.y, 1 / direction.z)
        var best: Hit?, tMax = maxDistance
        var stack = [Int32](); stack.reserveCapacity(64); stack.append(0)
        while let ni = stack.popLast() {
            let n = nodes[Int(ni)]
            guard Self.slab(origin, inv, n.lo, n.hi, tMax) != nil else { continue }
            if n.count > 0 {
                for k in Int(n.start)..<Int(n.start + n.count) {
                    let ti = Int(order[k]), t = triangles[ti]
                    let a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
                    let e1 = b - a, e2 = c - a, p = simd_cross(direction, e2), det = simd_dot(e1, p)
                    if abs(det) < 1e-20 { continue }
                    let id = 1 / det, s = origin - a, u = simd_dot(s, p) * id
                    if u < 0 || u > 1 { continue }
                    let q = simd_cross(s, e1), v = simd_dot(direction, q) * id
                    if v < 0 || u + v > 1 { continue }
                    let d = simd_dot(e2, q) * id
                    if d >= 0 && d <= tMax {
                        tMax = d
                        best = Hit(distance: d, triangle: ti, bary: SIMD3(1 - u - v, u, v), point: origin + d * direction)
                    }
                }
            } else {
                stack.append(ni + 1); stack.append(n.start)
            }
        }
        return best
    }

    /// Closest point of the mesh to `p` within `maxDistance` (`distance` is Euclidean).
    public func closest(to p: SIMD3<Float>, maxDistance: Float = .infinity) -> Hit? {
        guard !nodes.isEmpty else { return nil }
        var best: Hit?, best2 = maxDistance == .infinity ? Float.infinity : maxDistance * maxDistance
        var stack = [Int32](); stack.reserveCapacity(64); stack.append(0)
        while let ni = stack.popLast() {
            let n = nodes[Int(ni)]
            let d = simd_max(simd_max(n.lo - p, p - n.hi), .zero)
            guard simd_length_squared(d) < best2 else { continue }
            if n.count > 0 {
                for k in Int(n.start)..<Int(n.start + n.count) {
                    let ti = Int(order[k]), t = triangles[ti]
                    let (q, w) = Self.closestOnTriangle(p, positions[Int(t.x)], positions[Int(t.y)], positions[Int(t.z)])
                    let d2 = simd_length_squared(q - p)
                    if d2 < best2 { best2 = d2; best = Hit(distance: d2.squareRoot(), triangle: ti, bary: w, point: q) }
                }
            } else {
                // nearer child first (pushed last)
                let l = nodes[Int(ni) + 1], r = nodes[Int(n.start)]
                let dl = simd_length_squared(simd_max(simd_max(l.lo - p, p - l.hi), .zero))
                let dr = simd_length_squared(simd_max(simd_max(r.lo - p, p - r.hi), .zero))
                if dl < dr { stack.append(n.start); stack.append(ni + 1) } else { stack.append(ni + 1); stack.append(n.start) }
            }
        }
        return best
    }

    /// Triangles whose bounding box overlaps [lo, hi].
    public func overlapping(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>, _ body: (Int) -> Void) {
        guard !nodes.isEmpty else { return }
        var stack: [Int32] = [0]
        while let ni = stack.popLast() {
            let n = nodes[Int(ni)]
            guard all(n.lo .<= hi) && all(lo .<= n.hi) else { continue }
            if n.count > 0 { for k in Int(n.start)..<Int(n.start + n.count) { body(Int(order[k])) } }
            else { stack.append(ni + 1); stack.append(n.start) }
        }
    }

    /// Closest point on triangle abc to p, with its barycentric weights (Ericson, Real-Time Collision Detection 5.1.5).
    static func closestOnTriangle(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>)
        -> (SIMD3<Float>, SIMD3<Float>) {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return (a, SIMD3(1, 0, 0)) }
        let bp = p - b, d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return (b, SIMD3(0, 1, 0)) }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 { let v = d1 / (d1 - d3); return (a + v * ab, SIMD3(1 - v, v, 0)) }
        let cp = p - c, d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return (c, SIMD3(0, 0, 1)) }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 { let w = d2 / (d2 - d6); return (a + w * ac, SIMD3(1 - w, 0, w)) }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return (b + w * (c - b), SIMD3(0, 1 - w, w))
        }
        let denom = 1 / (va + vb + vc), v = vb * denom, w = vc * denom
        return (a + ab * v + ac * w, SIMD3(1 - v - w, v, w))
    }
}
