// EdgeAwareSmoothing.swift - takes the bumps out of a surface without rounding its edges (bilateral normal filter)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// A bilateral filter on the face normals (Zheng et al. 2011): each is averaged with the neighbours that already
/// point its way, so bumps even out and the two sides of an edge do not mix; the vertices then follow the filtered
/// normals (Sun et al. 2007). `sigmaNormal` is the trade-off, measured on a tilted cube after 60 Taubin passes: 0.25
/// lowers the error on faces (−21 %) and edges (−16 %); from 0.35 up it rounds the edges.
enum EdgeAwareSmoothing {
    /// `faces`: triangles (w = −1) or quads. `weights`: per-vertex step in [0, 1] (0 keeps the vertex).
    static func run(_ positions: inout [SIMD3<Double>], faces: [SIMD4<Int32>], iterations: Int = 20, vertexIterations: Int = 20,
                    sigmaNormal: Double = 0.25, weights: [Double]? = nil) {
        guard iterations > 0, !faces.isEmpty else { return }
        var around = [[Int32]](repeating: [], count: positions.count)      // faces of each vertex
        for (f, q) in faces.enumerated() { for k in 0..<PolyMesh.corners(q) { around[Int(q[k])].append(Int32(f)) } }
        let near = parallelMap(faces.count) { f -> [Int32] in               // faces sharing a vertex
            var out: [Int32] = []
            for k in 0..<PolyMesh.corners(faces[f]) { for g in around[Int(faces[f][k])] where g != Int32(f) && !out.contains(g) { out.append(g) } }
            return out
        }
        let start = positions
        func geometry(_ f: Int, _ p: [SIMD3<Double>]) -> (centre: SIMD3<Double>, normal: SIMD3<Double>, area: Double) {
            let q = faces[f], a = p[Int(q.x)], b = p[Int(q.y)], c = p[Int(q.z)]
            let quad = q.w >= 0, d = quad ? p[Int(q.w)] : a
            let n = quad ? simd_cross(c - a, d - b) : simd_cross(b - a, c - a), l = simd_length(n)
            return (quad ? (a + b + c + d) / 4 : (a + b + c) / 3, l > 0 ? n / l : .zero, l / 2)
        }
        let g = parallelMap(faces.count) { geometry($0, start) }
        var spacing = 0.0, pairs = 0.0
        for f in stride(from: 0, to: faces.count, by: 7) { for h in near[f] { spacing += simd_distance(g[f].centre, g[Int(h)].centre); pairs += 1 } }
        spacing /= max(1, pairs)
        let s2 = 1 / (2 * spacing * spacing), n2 = 1 / (2 * sigmaNormal * sigmaNormal)
        var normals = g.map(\.normal)
        for _ in 0..<iterations {
            let cur = normals
            normals = parallelMap(faces.count) { f in
                var sum = cur[f] * g[f].area
                for h in near[f] {
                    let h = Int(h)
                    sum += cur[h] * (g[h].area * exp(-simd_distance_squared(g[f].centre, g[h].centre) * s2 - simd_distance_squared(cur[f], cur[h]) * n2))
                }
                let l = simd_length(sum)
                return l > 0 ? sum / l : cur[f]
            }
        }
        for _ in 0..<vertexIterations {
            let cur = positions
            let centres = parallelMap(faces.count) { geometry($0, cur).centre }
            positions = parallelMap(cur.count) { v in
                guard !around[v].isEmpty else { return cur[v] }
                var move = SIMD3<Double>.zero
                for f in around[v] { let n = normals[Int(f)]; move += n * simd_dot(n, centres[Int(f)] - cur[v]) }
                let to = cur[v] + move / Double(around[v].count) * (weights?[v] ?? 1)
                // bumps are under a cell: nothing has further to go
                let d = to - start[v], l = simd_length(d)
                return l > spacing ? start[v] + d * (spacing / l) : to
            }
        }
        // thin parts can fold: their vertices go back, ring by ring, until the surface is as clean as it came
        let tris = faces.flatMap { q in q.w >= 0 ? [SIMD3(q.x, q.y, q.z), SIMD3(q.x, q.z, q.w)] : [SIMD3(q.x, q.y, q.z)] }
        var watched = tris
        for round in 0..<8 {
            let p = positions.map { SIMD3<Float>($0) }
            let bad = MeshRepair.defects(p, watched)
            if bad.vertices.isEmpty { break }
            var zone = bad.vertices
            for _ in 0...round { for v in zone { for f in around[Int(v)] { let q = faces[Int(f)]; for k in 0..<PolyMesh.corners(q) { zone.insert(q[k]) } } } }
            for v in zone { positions[Int(v)] = start[Int(v)] }
            watched = MeshRepair.surroundings(of: zone, p, tris)      // the rest did not move
        }
    }

    static func parallelMap<T>(_ n: Int, _ body: (Int) -> T) -> [T] {
        guard n > 0 else { return [] }
        return [T](unsafeUninitializedCapacity: n) { buf, count in
            let base = buf.baseAddress!
            let chunks = min(64, n)
            DispatchQueue.concurrentPerform(iterations: chunks) { c in
                for i in (c * n / chunks)..<((c + 1) * n / chunks) { (base + i).initialize(to: body(i)) }
            }
            count = n
        }
    }
}
