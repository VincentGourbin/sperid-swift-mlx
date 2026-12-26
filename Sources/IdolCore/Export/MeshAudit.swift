// MeshAudit.swift - what makes a mesh usable, measured: defects, topology, quads, distance to a reference surface
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

public struct MeshAudit: Sendable, CustomStringConvertible {
    public var faces = 0, triangles = 0, quads = 0, vertices = 0
    /// Zero-area triangles, triangles whose smallest angle is under 5° (shading artefacts), self-intersecting pairs.
    public var degenerate = 0, slivers = 0, selfIntersections = 0
    /// Edges with one face (holes) or more than two.
    public var boundaryEdges = 0, nonManifoldEdges = 0
    public var shells = 0
    /// Share of vertices with four edges (regular quad flow; animation wants most of them).
    public var valence4Share = 0.0
    /// Against the reference: triangles facing the other way, and the surface distance in % of the reference's
    /// bounding-box diagonal (mesh → reference and reference → mesh, merged).
    public var flipped = 0
    public var distanceMean = 0.0, distanceP95 = 0.0, distanceMax = 0.0
    public var hasReference = false

    public var description: String {
        var s = String(format: "%d faces (%d quads, %d triangles), %d vertices, %d shell(s); degenerate %d, slivers %d (%.2f %%), self-intersections %d, boundary edges %d, non-manifold edges %d; valence-4 %.1f %%",
                       faces, quads, faces - quads, vertices, shells, degenerate, slivers,
                       100 * Double(slivers) / Double(max(1, triangles)), selfIntersections, boundaryEdges, nonManifoldEdges, 100 * valence4Share)
        if hasReference {
            s += String(format: "; vs reference: flipped %d, distance mean %.3f %% p95 %.3f %% max %.3f %% of the diagonal",
                        flipped, distanceMean, distanceP95, distanceMax)
        }
        return s
    }

    public static func measure(_ mesh: PolyMesh, reference: PolyMesh? = nil, samples: Int = 40_000) -> MeshAudit {
        var a = MeshAudit()
        let (tris, _) = mesh.triangulated()
        a.faces = mesh.faces.count; a.quads = mesh.quadCount; a.triangles = tris.count
        let p = mesh.positions
        let (lo, hi) = mesh.bounds
        let diag = max(simd_length(hi - lo), 1e-12)
        // edges and valence
        var edgeFaces: [UInt64: Int] = [:]
        edgeFaces.reserveCapacity(2 * mesh.faces.count * 2)
        var neighbours = [Set<Int32>](repeating: [], count: p.count)
        for f in mesh.faces {
            let n = PolyMesh.corners(f)
            for k in 0..<n {
                let u = f[k], v = f[(k + 1) % n]
                edgeFaces[UInt64(UInt32(min(u, v))) << 32 | UInt64(UInt32(max(u, v))), default: 0] += 1
                neighbours[Int(u)].insert(v); neighbours[Int(v)].insert(u)
            }
        }
        for (_, c) in edgeFaces { if c == 1 { a.boundaryEdges += 1 } else if c > 2 { a.nonManifoldEdges += 1 } }
        let used = neighbours.filter { !$0.isEmpty }
        a.vertices = used.count
        a.valence4Share = Double(used.filter { $0.count == 4 }.count) / Double(max(1, used.count))
        // shells
        var parent = Array(0..<Int32(p.count))
        func find(_ x: Int32) -> Int32 { var x = x; while parent[Int(x)] != x { parent[Int(x)] = parent[Int(parent[Int(x)])]; x = parent[Int(x)] }; return x }
        for f in mesh.faces { let r = find(f.x); for k in 1..<PolyMesh.corners(f) { let o = find(f[k]); if o != r { parent[Int(o)] = r } } }
        a.shells = Set(p.indices.filter { !neighbours[$0].isEmpty }.map { find(Int32($0)) }).count
        // triangle quality
        let sinMin = sin(Float(5) * .pi / 180)
        for t in tris {
            let x = p[Int(t.x)], y = p[Int(t.y)], z = p[Int(t.z)]
            let cr = simd_length(simd_cross(y - x, z - x))
            if cr <= 1e-12 * Float(diag * diag) { a.degenerate += 1; continue }
            let ls = [simd_length(y - x), simd_length(z - y), simd_length(x - z)]
            // smallest angle is opposite the shortest side: sin = |cross| / (product of the two other sides)
            let sorted = ls.sorted()
            if cr / (sorted[1] * sorted[2]) < sinMin { a.slivers += 1 }
        }
        a.selfIntersections = selfIntersections(p, tris)
        if let reference {
            a.hasReference = true
            let ref = reference.bvh()
            let (rlo, rhi) = reference.bounds
            let rdiag = Double(max(simd_length(rhi - rlo), 1e-12))
            var d = sampleDistances(mesh: p, tris, to: ref, samples: samples)
            d += sampleDistances(mesh: reference.positions, reference.triangulated().triangles, to: mesh.bvh(), samples: samples)
            d.sort()
            a.distanceMean = 100 * d.reduce(0, +) / Double(max(1, d.count)) / rdiag
            a.distanceP95 = 100 * (d.isEmpty ? 0 : d[min(d.count - 1, Int(0.95 * Double(d.count)))]) / rdiag
            a.distanceMax = 100 * (d.last ?? 0) / rdiag
            // flipped: the face normal against the reference's at the closest point, when that point is near
            let near = Float(0.01 * rdiag)
            for t in tris {
                let x = p[Int(t.x)], y = p[Int(t.y)], z = p[Int(t.z)]
                let n = simd_cross(y - x, z - x)
                guard simd_length(n) > 0, let h = ref.closest(to: (x + y + z) / 3, maxDistance: near) else { continue }
                let rt = ref.triangles[h.triangle]
                let rn = simd_cross(ref.positions[Int(rt.y)] - ref.positions[Int(rt.x)], ref.positions[Int(rt.z)] - ref.positions[Int(rt.x)])
                if simd_dot(simd_normalize(n), simd_normalize(rn)) < -0.5 { a.flipped += 1 }
            }
        }
        return a
    }

    /// Area-uniform points on the triangles (deterministic) → distance to `target`.
    static func sampleDistances(mesh p: [SIMD3<Float>], _ tris: [SIMD3<Int32>], to target: MeshBVH, samples: Int) -> [Double] {
        guard !tris.isEmpty else { return [] }
        var cum = [Double](); cum.reserveCapacity(tris.count)
        var total = 0.0
        for t in tris { total += Double(simd_length(simd_cross(p[Int(t.y)] - p[Int(t.x)], p[Int(t.z)] - p[Int(t.x)]))) / 2; cum.append(total) }
        var out = [Double](repeating: 0, count: samples)
        out.withUnsafeMutableBufferPointer { buf in
            DispatchQueue.concurrentPerform(iterations: 16) { chunk in
                var rng = UInt64(0x9E37_79B9_7F4A_7C15) &* UInt64(chunk + 1)
                func next() -> Float { rng = rng &* 6364136223846793005 &+ 1442695040888963407; return Float(rng >> 40) / Float(1 << 24) }
                for s in stride(from: chunk, to: samples, by: 16) {
                    let target0 = (Double(s) + 0.5) / Double(samples) * total
                    var l = 0, h = cum.count - 1
                    while l < h { let m = (l + h) / 2; if cum[m] < target0 { l = m + 1 } else { h = m } }
                    let t = tris[l]
                    var u = next(), v = next()
                    if u + v > 1 { u = 1 - u; v = 1 - v }
                    let q = p[Int(t.x)] + u * (p[Int(t.y)] - p[Int(t.x)]) + v * (p[Int(t.z)] - p[Int(t.x)])
                    buf[s] = Double(target.closest(to: q)?.distance ?? 0)
                }
            }
        }
        return out
    }

    /// Pairs of triangles that share no vertex and cross (an edge of one goes through the other).
    static func selfIntersections(_ p: [SIMD3<Float>], _ tris: [SIMD3<Int32>]) -> Int {
        selfIntersectingPairs(p, tris).count
    }

    /// The crossing pairs (i < j).
    static func selfIntersectingPairs(_ p: [SIMD3<Float>], _ tris: [SIMD3<Int32>]) -> [(Int, Int)] {
        let bvh = MeshBVH(positions: p, triangles: tris)
        let chunks = 32
        var found = [[(Int, Int)]](repeating: [], count: chunks)
        found.withUnsafeMutableBufferPointer { cbuf in
            DispatchQueue.concurrentPerform(iterations: chunks) { c in
                var n: [(Int, Int)] = []
                for i in stride(from: c, to: tris.count, by: chunks) {
                    let t = tris[i]
                    let a = p[Int(t.x)], b = p[Int(t.y)], d = p[Int(t.z)]
                    bvh.overlapping(simd_min(a, simd_min(b, d)), simd_max(a, simd_max(b, d))) { j in
                        guard j > i else { return }
                        let u = tris[j]
                        for v in [u.x, u.y, u.z] where v == t.x || v == t.y || v == t.z { return }
                        let e = p[Int(u.x)], f = p[Int(u.y)], g = p[Int(u.z)]
                        if segmentsCross((a, b, d), e, f, g) || segmentsCross((e, f, g), a, b, d) { n.append((i, j)) }
                    }
                }
                cbuf[c] = n
            }
        }
        return found.flatMap { $0 }
    }

    /// Does an edge of triangle `edges` pass through triangle abc (strictly inside both)?
    static func segmentsCross(_ edges: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>), _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> Bool {
        let n = simd_cross(b - a, c - a)
        // no array here: this runs for every pair of neighbouring triangles, millions of times per export
        let d0 = simd_dot(n, edges.0 - a), d1 = simd_dot(n, edges.1 - a), d2 = simd_dot(n, edges.2 - a)
        func crosses(_ s: SIMD3<Float>, _ ds: Float, _ e: SIMD3<Float>, _ de: Float) -> Bool {
            guard (ds > 0 && de < 0) || (ds < 0 && de > 0) else { return false }
            let x = s + (ds / (ds - de)) * (e - s)
            let w0 = simd_dot(n, simd_cross(b - a, x - a)), w1 = simd_dot(n, simd_cross(c - b, x - b)), w2 = simd_dot(n, simd_cross(a - c, x - c))
            return w0 > 0 && w1 > 0 && w2 > 0
        }
        return crosses(edges.0, d0, edges.1, d1) || crosses(edges.1, d1, edges.2, d2) || crosses(edges.2, d2, edges.0, d0)
    }
}
