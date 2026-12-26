// MeshRepair.swift - untangles crossing or folded faces by local smoothing; connectivity never changes
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

enum MeshRepair {
    /// Moves the vertices of crossing triangle pairs and of folded triangles towards their neighbours' mean, over a
    /// zone that widens while a defect resists. A closed manifold stays one. Returns the crossing pairs left.
    @discardableResult
    static func untangle(_ positions: inout [SIMD3<Float>], triangles tris: [SIMD3<Int32>], neighbours: [[Int32]],
                         rounds: Int = 24) -> Int {
        var bad = defects(positions, tris)
        guard bad.crossing + bad.folded > 0 else { return 0 }
        let all = surroundings(of: bad.vertices, positions, tris)
        var best = positions, bestCount = bad.crossing + bad.folded, last = 0
        for round in 0..<rounds where bad.crossing + bad.folded > 0 {
            var zone = bad.vertices
            for _ in 0..<(round / 6) { for v in zone { zone.formUnion(neighbours[Int(v)]) } }
            // what does not move this round was clean at the last one: only the surroundings of the zone are checked
            let near = surroundings(of: zone, positions, all)
            for _ in 0..<2 {
                let src = positions
                for v in zone where !neighbours[Int(v)].isEmpty {
                    var mean = SIMD3<Float>.zero
                    for n in neighbours[Int(v)] { mean += src[Int(n)] }
                    positions[Int(v)] += 0.5 * (mean / Float(neighbours[Int(v)].count) - src[Int(v)])
                }
            }
            if round % 3 == 2 {
                // the two sides of a thin part that went through each other: each a little outwards
                var normal: [Int32: SIMD3<Float>] = [:], edge: [Int32: Float] = [:]
                for t in near where zone.contains(t.x) || zone.contains(t.y) || zone.contains(t.z) {
                    let a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
                    let n = simd_cross(b - a, c - a), l = simd_length(b - a)
                    for v in [t.x, t.y, t.z] { normal[v, default: .zero] += n; edge[v] = max(edge[v] ?? 0, l) }
                }
                for v in zone { if let n = normal[v], simd_length(n) > 0 { positions[Int(v)] += simd_normalize(n) * (0.1 * (edge[v] ?? 0)) } }
            }
            bad = defects(positions, near)
            if bad.crossing + bad.folded < bestCount { best = positions; bestCount = bad.crossing + bad.folded; last = round }
            if round - last >= 12 { break }
        }
        positions = best
        return bestCount == 0 ? 0 : MeshAudit.selfIntersections(positions, tris)
    }

    /// The triangles within half a dozen edges of `vertices`: enough to watch while only those move. Checking these
    /// instead of all 200 000 takes an export from 16 s to a few.
    static func surroundings(of vertices: Set<Int32>, _ p: [SIMD3<Float>], _ tris: [SIMD3<Int32>]) -> [SIMD3<Int32>] {
        var edge: Float = 0
        for t in tris { edge += simd_distance(p[Int(t.x)], p[Int(t.y)]) }
        let cell = max(3 * edge / Float(max(1, tris.count)), 1e-9)
        func key(_ q: SIMD3<Float>) -> SIMD3<Int32> { SIMD3<Int32>((q / cell).rounded(.down)) }
        var marked = Set<SIMD3<Int32>>()
        for v in vertices {
            let k = key(p[Int(v)])
            for z in Int32(-2)...2 { for y in Int32(-2)...2 { for x in Int32(-2)...2 { marked.insert(k &+ SIMD3(x, y, z)) } } }
        }
        let inside = EdgeAwareSmoothing.parallelMap(p.count) { marked.contains(key(p[$0])) }
        return tris.filter { inside[Int($0.x)] || inside[Int($0.y)] || inside[Int($0.z)] }
    }

    /// Crossing pairs, and triangles facing away from the surface around them (their three neighbours).
    static func defects(_ p: [SIMD3<Float>], _ tris: [SIMD3<Int32>]) -> (vertices: Set<Int32>, crossing: Int, folded: Int) {
        var out = Set<Int32>()
        let pairs = MeshAudit.selfIntersectingPairs(p, tris)
        for (i, j) in pairs { for t in [tris[i], tris[j]] { out.insert(t.x); out.insert(t.y); out.insert(t.z) } }
        var vertexNormal = [SIMD3<Float>](repeating: .zero, count: p.count)
        let normals = tris.map { t in simd_cross(p[Int(t.y)] - p[Int(t.x)], p[Int(t.z)] - p[Int(t.x)]) }
        // a fan is closed when the edges around the vertex cancel out; at the rim of a partial list nothing is judged
        var rim = [SIMD3<Float>](repeating: .zero, count: p.count), size = [Float](repeating: 0, count: p.count)
        for (t, n) in zip(tris, normals) {
            for k in 0..<3 {
                let v = Int(t[k]), e = p[Int(t[(k + 2) % 3])] - p[Int(t[(k + 1) % 3])]
                vertexNormal[v] += n; rim[v] += e; size[v] += simd_length(e)
            }
        }
        var folded = 0
        for (t, n) in zip(tris, normals) {
            // against the fans of its corners without itself: a fold is opposite to all three
            let around = [t.x, t.y, t.z].map { simd_dot(n, vertexNormal[Int($0)] - n) }
            if around.allSatisfy({ $0 < 0 }), [t.x, t.y, t.z].allSatisfy({ simd_length(rim[Int($0)]) <= 1e-3 * size[Int($0)] }) { folded += 1; out.insert(t.x); out.insert(t.y); out.insert(t.z) }
        }
        return (out, pairs.count, folded)
    }

    static func neighbours(_ faces: [SIMD4<Int32>], count: Int) -> [[Int32]] {
        var nb = [[Int32]](repeating: [], count: count)
        func add(_ a: Int32, _ b: Int32) { if !nb[Int(a)].contains(b) { nb[Int(a)].append(b) } }
        for q in faces {
            let n = PolyMesh.corners(q)
            for k in 0..<n { let a = q[k], b = q[(k + 1) % n]; add(a, b); add(b, a) }
        }
        return nb
    }
}

extension PolyMesh {
    /// `MeshRepair.untangle`; normals recomputed when something moved.
    @discardableResult
    mutating func untangle() -> Int {
        let before = positions
        let left = MeshRepair.untangle(&positions, triangles: triangulated().triangles,
                                       neighbours: MeshRepair.neighbours(faces, count: positions.count))
        if positions != before { computeNormals() }
        return left
    }
}
