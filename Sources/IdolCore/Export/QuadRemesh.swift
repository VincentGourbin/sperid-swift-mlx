// QuadRemesh.swift - an all-quad mesh for animation: decimate, pair triangles along a 4-RoSy field, split, project
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// Closed by construction (every step keeps a closed 2-manifold closed):
/// 1. quadric decimation of the dense surface to ≈ `quads / 2` triangles;
/// 2. a smooth 4-direction field (4-RoSy) on it, started from the up axis projected on each tangent plane, so
///    edge loops run round limbs and bodies the way an animator wants them;
/// 3. neighbouring triangles paired into quads, best-aligned and squarest first;
/// 4. one split of every face into quads (edge midpoints + face centre: a quad gives 4, a leftover triangle 3);
/// 5. every vertex projected on the dense surface, then tangential relaxation (evens the quads, keeps the shape).
public enum QuadRemesh {
    public struct Options: Sendable {
        public var quads = 8000
        public var relaxIterations = 8
        public init(quads: Int = 8000) { self.quads = quads }
    }

    public static func remesh(_ dense: PolyMesh, options: Options = .init()) -> PolyMesh {
        var base = LowPoly.decimate(dense, targetTriangles: max(64, options.quads / 2))
        base.computeNormals()
        let field = orientationField(base)
        let paired = pairTriangles(base, field: field)
        var quads = split(paired)
        let bvh = dense.bvh()
        // every move that makes faces cross is undone for the vertices of those faces (thin parts: a projection can
        // land on the far side, a relaxation can push through)
        var safe = quads.positions
        func step(_ body: (inout PolyMesh) -> Void) {
            body(&quads)
            for _ in 0..<4 {
                let tris = quads.triangulated().triangles
                let pairs = MeshAudit.selfIntersectingPairs(quads.positions, tris)
                if pairs.isEmpty { break }
                for (i, j) in pairs { for t in [tris[i], tris[j]] { for v in [t.x, t.y, t.z] { quads.positions[Int(v)] = safe[Int(v)] } } }
            }
            safe = quads.positions
        }
        step { project(&$0, on: bvh) }
        for _ in 0..<options.relaxIterations { step { relax(&$0) }; step { project(&$0, on: bvh) } }
        quads.computeNormals()
        return quads
    }

    // MARK: - 4-RoSy field

    /// One unit tangent per vertex (any of its four quarter-turns stands for the same cross).
    static func orientationField(_ m: PolyMesh, iterations: Int = 200) -> [SIMD3<Float>] {
        let n = m.normals
        var nb = [Set<Int32>](repeating: [], count: m.positions.count)
        for q in m.faces { let c = PolyMesh.corners(q); for k in 0..<c { nb[Int(q[k])].insert(q[(k + 1) % c]); nb[Int(q[(k + 1) % c])].insert(q[k]) } }
        let neighbours = nb.map { Array($0) }
        func tangent(_ v: SIMD3<Float>, _ i: Int) -> SIMD3<Float> {
            var t = v - n[i] * simd_dot(n[i], v)
            if simd_length(t) < 1e-6 { t = simd_cross(n[i], abs(n[i].x) < 0.9 ? SIMD3(1, 0, 0) : SIMD3(0, 0, 1)) }
            return simd_normalize(t)
        }
        var o = m.positions.indices.map { tangent(SIMD3(0, 1, 0), $0) }
        /// The quarter-turn of `b` (about `nb`) closest to `a`.
        func closest(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ nB: SIMD3<Float>) -> SIMD3<Float> {
            let b2 = simd_cross(nB, b)
            let cands = [b, b2, -b, -b2]
            return cands.max { simd_dot(a, $0) < simd_dot(a, $1) }!
        }
        for _ in 0..<iterations {
            for i in o.indices {
                var sum = o[i]
                for j in neighbours[i] { sum += closest(sum, o[Int(j)], n[Int(j)]) }
                o[i] = tangent(sum, i)
            }
        }
        return o
    }

    // MARK: - pairing

    /// Greedy matching over the interior edges: two triangles become one quad when the quad is convex, nearly
    /// flat, and its sides follow the field; cost = squareness + misalignment.
    static func pairTriangles(_ m: PolyMesh, field: [SIMD3<Float>]) -> PolyMesh {
        let tris = m.faces
        var edgeTris: [UInt64: [Int]] = [:]
        for (t, q) in tris.enumerated() { for k in 0..<3 { let a = q[k], b = q[(k + 1) % 3]; edgeTris[UInt64(UInt32(min(a, b))) << 32 | UInt64(UInt32(max(a, b))), default: []].append(t) } }
        var cands: [(cost: Float, t0: Int, t1: Int, quad: SIMD4<Int32>)] = []
        let p = m.positions
        for (key, ts) in edgeTris where ts.count == 2 {
            let a = Int32(key >> 32), b = Int32(key & 0xffff_ffff)
            let q0 = tris[ts[0]], q1 = tris[ts[1]]
            // corners opposite the shared edge
            let c0 = [q0.x, q0.y, q0.z].first { $0 != a && $0 != b }!, c1 = [q1.x, q1.y, q1.z].first { $0 != a && $0 != b }!
            // quad in the orientation of triangle 0: start after the shared edge
            let s = [q0.x, q0.y, q0.z]
            let k = s.firstIndex(of: c0)!
            let quad = SIMD4(c0, s[(k + 1) % 3], c1, s[(k + 2) % 3])
            let v = (0..<4).map { p[Int(quad[$0])] }
            let n0 = simd_normalize(simd_cross(p[Int(q0.y)] - p[Int(q0.x)], p[Int(q0.z)] - p[Int(q0.x)]))
            let n1 = simd_normalize(simd_cross(p[Int(q1.y)] - p[Int(q1.x)], p[Int(q1.z)] - p[Int(q1.x)]))
            guard simd_dot(n0, n1) > 0.7 else { continue }      // ≤ 45° fold
            let nq = simd_normalize(n0 + n1)
            var convex = true, square: Float = 0, align: Float = 0
            let centre = (v[0] + v[1] + v[2] + v[3]) / 4
            var dir = SIMD3<Float>.zero
            for i in 0..<4 { dir += field[Int(quad[i])] }
            for i in 0..<4 {
                let e0 = simd_normalize(v[(i + 1) % 4] - v[i]), e1 = simd_normalize(v[(i + 3) % 4] - v[i])
                if simd_dot(simd_cross(e0, e1), nq) <= 0.05 { convex = false }
                square += abs(simd_dot(e0, e1))                    // 0 for right angles
                // side vs field: best of the four directions
                let f = field[Int(quad[i])]
                align += 1 - max(abs(simd_dot(e0, f)), abs(simd_dot(e0, simd_cross(nq, f))))
            }
            _ = centre; _ = dir
            guard convex else { continue }
            cands.append((square / 4 + align / 4, ts[0], ts[1], quad))
        }
        cands.sort { $0.cost < $1.cost || ($0.cost == $1.cost && $0.t0 < $1.t0) }
        // greedy matching, then short augmenting paths (free – matched – … – free, ≤ 7 edges) to place leftovers
        var mate = [Int](repeating: -1, count: tris.count)
        var options = [[(other: Int, cand: Int)]](repeating: [], count: tris.count)
        for (i, c) in cands.enumerated() { options[c.t0].append((c.t1, i)); options[c.t1].append((c.t0, i)) }
        var chosen = [Int](repeating: -1, count: tris.count)        // candidate index of each triangle's pair
        for (i, c) in cands.enumerated() where mate[c.t0] < 0 && mate[c.t1] < 0 {
            mate[c.t0] = c.t1; mate[c.t1] = c.t0; chosen[c.t0] = i; chosen[c.t1] = i
        }
        func augment(_ t: Int, _ depth: Int, _ visited: inout Set<Int>) -> Bool {
            guard depth > 0 else { return false }
            for (u, ci) in options[t] where !visited.contains(u) {
                visited.insert(u)
                if mate[u] < 0 {
                    mate[t] = u; mate[u] = t; chosen[t] = ci; chosen[u] = ci
                    return true
                }
                let v = mate[u]
                guard !visited.contains(v) else { continue }
                visited.insert(v)
                // u leaves v for t; v must find someone else
                mate[v] = -1
                if augment(v, depth - 1, &visited) {
                    mate[t] = u; mate[u] = t; chosen[t] = ci; chosen[u] = ci
                    return true
                }
                mate[v] = u
            }
            return false
        }
        for t in tris.indices where mate[t] < 0 {
            var visited: Set<Int> = [t]
            _ = augment(t, 4, &visited)
        }
        var out = PolyMesh()
        out.positions = m.positions
        for t in tris.indices where mate[t] > t { out.faces.append(cands[chosen[t]].quad) }
        for (t, q) in tris.enumerated() where mate[t] < 0 { out.faces.append(q) }
        if ProcessInfo.processInfo.environment["IDOL_PRINT_TIMING"] != nil {
            print("  quad pairing: \(out.quadCount) quads, \(out.faces.count - out.quadCount) triangles left of \(tris.count)")
        }
        return out
    }

    // MARK: - split, project, relax

    /// Every face into quads: corner, edge midpoint, centre, edge midpoint.
    static func split(_ m: PolyMesh) -> PolyMesh {
        var out = PolyMesh()
        out.positions = m.positions
        var mid: [UInt64: Int32] = [:]
        func edge(_ a: Int32, _ b: Int32) -> Int32 {
            let key = UInt64(UInt32(min(a, b))) << 32 | UInt64(UInt32(max(a, b)))
            if let i = mid[key] { return i }
            out.positions.append((m.positions[Int(a)] + m.positions[Int(b)]) / 2)
            mid[key] = Int32(out.positions.count - 1)
            return mid[key]!
        }
        for q in m.faces {
            let n = PolyMesh.corners(q)
            var c = SIMD3<Float>.zero
            for k in 0..<n { c += m.positions[Int(q[k])] }
            out.positions.append(c / Float(n))
            let centre = Int32(out.positions.count - 1)
            for k in 0..<n {
                let prev = q[(k + n - 1) % n], cur = q[k], next = q[(k + 1) % n]
                out.faces.append(SIMD4(cur, edge(cur, next), centre, edge(prev, cur)))
            }
        }
        return out
    }

    /// Closest point of the dense surface — unless it faces away (the far side of a thin part): then the first hit
    /// along the vertex normal, from just outside; else the vertex stays.
    static func project(_ m: inout PolyMesh, on bvh: MeshBVH) {
        m.computeNormals()
        let src = m.positions, normals = m.normals
        var edge: Float = 0, count = 0
        for q in m.faces { edge += simd_length(src[Int(q.y)] - src[Int(q.x)]); count += 1 }
        let reach = 2 * edge / Float(max(1, count))
        func faceNormal(_ h: MeshBVH.Hit) -> SIMD3<Float> {
            let t = bvh.triangles[h.triangle]
            return simd_normalize(simd_cross(bvh.positions[Int(t.y)] - bvh.positions[Int(t.x)], bvh.positions[Int(t.z)] - bvh.positions[Int(t.x)]))
        }
        var dst = src
        dst.withUnsafeMutableBufferPointer { buf in
            DispatchQueue.concurrentPerform(iterations: 32) { c in
                for i in stride(from: c, to: src.count, by: 32) {
                    let n = normals[i]
                    if let h = bvh.closest(to: src[i]), simd_dot(faceNormal(h), n) > 0.3 { buf[i] = h.point; continue }
                    if let h = bvh.raycast(src[i] + n * reach, -n, maxDistance: 2 * reach), simd_dot(faceNormal(h), n) > 0 { buf[i] = h.point }
                }
            }
        }
        m.positions = dst
    }

    /// Each vertex moves half-way to the mean of its neighbours, within its tangent plane.
    static func relax(_ m: inout PolyMesh) {
        m.computeNormals()
        var sum = [SIMD3<Float>](repeating: .zero, count: m.positions.count), cnt = [Float](repeating: 0, count: m.positions.count)
        for q in m.faces {
            let n = PolyMesh.corners(q)
            for k in 0..<n { let a = Int(q[k]), b = Int(q[(k + 1) % n]); sum[a] += m.positions[b]; cnt[a] += 1; sum[b] += m.positions[a]; cnt[b] += 1 }
        }
        for i in m.positions.indices where cnt[i] > 0 {
            let d = sum[i] / cnt[i] - m.positions[i], nn = m.normals[i]
            m.positions[i] += 0.5 * (d - nn * simd_dot(nn, d))
        }
    }
}
