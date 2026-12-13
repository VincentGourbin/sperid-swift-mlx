// UVAtlas.swift - UV unwrapping: near-planar charts, projected, packed into one square atlas
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// Charts grow face by face while every normal stays within `coneDegrees` of the chart's mean normal, then each
/// chart is projected on its mean plane (no fold: every face points within the cone), turned to its smallest
/// bounding rectangle and packed (skyline, bottom-left) with a texel margin. Faces may be triangles or quads.
public enum UVAtlas {
    public struct Options: Sendable {
        public var size = 2048
        /// Empty texels around every chart (bleeding and mip-mapping).
        public var marginTexels = 2
        public var coneDegrees: Float = 60
        /// A chart covering less than this share of its convex hull is cut in two (concave charts waste the atlas).
        public var minFill: Float = 0.55
        public init(size: Int = 2048, marginTexels: Int = 2, coneDegrees: Float = 60) {
            self.size = size; self.marginTexels = marginTexels; self.coneDegrees = coneDegrees
        }
    }

    public struct Report: Sendable, CustomStringConvertible {
        public var charts = 0
        /// Texels covered by a face / all texels.
        public var utilisation = 0.0
        /// Area-weighted standard deviation / mean of the texel density (√(uv area / 3D area)).
        public var densitySpread = 0.0
        /// Texels covered by two faces (must be 0).
        public var overlaps = 0
        public var description: String {
            String(format: "%d charts, utilisation %.1f %%, texel-density spread %.1f %%, overlapping texels %d",
                   charts, 100 * utilisation, 100 * densitySpread, overlaps)
        }
    }

    /// Fills `mesh.uvs` / `mesh.faceUVs` (v up, OpenGL / USD convention); returns the chart of every face.
    @discardableResult
    public static func unwrap(_ mesh: inout PolyMesh, options: Options = .init()) -> [Int32] {
        var charts = segment(mesh, cosCone: cos(options.coneDegrees * .pi / 180))
        smoothBoundaries(mesh, &charts, cosCone: cos(options.coneDegrees * .pi / 180))
        var work: [(faces: [Int32], cone: Float)] = []
        do {
            var groups = [[Int32]](repeating: [], count: Int(charts.max().map { $0 + 1 } ?? 0))
            for (f, c) in charts.enumerated() { groups[Int(c)].append(Int32(f)) }
            work = groups.map { ($0, options.coneDegrees) }
        }
        // a chart whose projection folds (a face upside down, or two faces on one spot) is split with a narrower cone
        var members: [[Int32]] = []
        let adjacency = faceAdjacency(mesh)
        while let (faces, cone) = work.popLast() {
            let folded = faces.count > 1 && folds(mesh, faces)
            let concave = !folded && faces.count > 16 && fillRatio(mesh, faces) < options.minFill
            if !folded && !concave { members.append(faces); continue }
            let narrower = folded ? cone * 0.7 : cone
            var groups: [[Int32]] = []
            if folded {
                let sub = segment(mesh, cosCone: cos(narrower * .pi / 180), subset: faces)
                var byChart: [Int32: [Int32]] = [:]
                for f in faces { byChart[sub[Int(f)], default: []].append(f) }
                groups = byChart.keys.sorted().map { byChart[$0]! }
            }
            if groups.count <= 1 { groups = bisect(mesh, faces, adjacency) }
            for g in groups where !g.isEmpty { work.append((g, narrower)) }
        }
        members = mergeSmall(mesh, members, maxFaces: 24)
        for (c, faces) in members.enumerated() { for f in faces { charts[Int(f)] = Int32(c) } }
        // project every chart on its mean plane; one UV vertex per (chart, position)
        var uvs: [SIMD2<Float>] = []
        var faceUVs = [SIMD4<Int32>](repeating: SIMD4(repeating: -1), count: mesh.faces.count)
        var rects: [(lo: SIMD2<Float>, hi: SIMD2<Float>, first: Int, count: Int)] = []
        for faces in members {
            var n = SIMD3<Float>.zero
            for f in faces { n += faceNormal(mesh, mesh.faces[Int(f)]) }
            n = simd_length(n) > 0 ? simd_normalize(n) : SIMD3(0, 0, 1)
            let t = simd_normalize(abs(n.x) < 0.9 ? simd_cross(n, SIMD3(1, 0, 0)) : simd_cross(n, SIMD3(0, 1, 0)))
            let b = simd_cross(n, t)
            var local: [Int32: Int32] = [:]
            let first = uvs.count
            for f in faces {
                let q = mesh.faces[Int(f)]
                var r = SIMD4<Int32>(repeating: -1)
                for k in 0..<PolyMesh.corners(q) {
                    if let i = local[q[k]] { r[k] = i; continue }
                    let p = mesh.positions[Int(q[k])]
                    uvs.append(SIMD2(simd_dot(p, t), simd_dot(p, b)))
                    local[q[k]] = Int32(uvs.count - 1); r[k] = Int32(uvs.count - 1)
                }
                faceUVs[Int(f)] = r
            }
            // smallest bounding rectangle over 18 rotations (5° steps), longest side horizontal
            let pts = Array(uvs[first...])
            var best = (area: Float.infinity, angle: Float(0))
            for s in 0..<18 {
                let a = Float(s) * .pi / 36, c = cos(a), sn = sin(a)
                var lo = SIMD2<Float>(repeating: .infinity), hi = -lo
                for p in pts { let r = SIMD2(c * p.x - sn * p.y, sn * p.x + c * p.y); lo = simd_min(lo, r); hi = simd_max(hi, r) }
                let ar = (hi - lo).x * (hi - lo).y
                if ar < best.area { best = (ar, a) }
            }
            let c = cos(best.angle), sn = sin(best.angle)
            var lo = SIMD2<Float>(repeating: .infinity), hi = -lo
            for i in first..<uvs.count {
                let r = SIMD2(c * uvs[i].x - sn * uvs[i].y, sn * uvs[i].x + c * uvs[i].y)
                    uvs[i] = r
            }
            for i in first..<uvs.count { lo = simd_min(lo, uvs[i]); hi = simd_max(hi, uvs[i]) }
            if (hi - lo).y > (hi - lo).x {
                // flipping x/y mirrors the chart: swap back with a rotation instead (x, y) → (−y, x)
                for i in first..<uvs.count { uvs[i] = SIMD2(-uvs[i].y, uvs[i].x) }
                lo = SIMD2(repeating: .infinity); hi = -lo
                for i in first..<uvs.count { lo = simd_min(lo, uvs[i]); hi = simd_max(hi, uvs[i]) }
            }
            rects.append((lo, hi, first, uvs.count - first))
        }
        // texels per metre: the largest that packs, by bisection
        var shapes: [UVPacking.Shape] = []
        for (k, r) in rects.enumerated() {
            var tris: [SIMD2<Float>] = []
            for f in members[k] {
                let u = faceUVs[Int(f)], q = mesh.faces[Int(f)]
                let corners = q.w >= 0 ? [0, 1, 2, 0, 2, 3] : [0, 1, 2]
                for c in corners { tris.append(uvs[Int(u[c])] - r.lo) }
            }
            shapes.append(.init(triangles: tris, extent: r.hi - r.lo))
        }
        let size = options.size
        guard let placement = UVPacking.pack(shapes, size: size, margin: Float(options.marginTexels)) else { return charts }
        for (k, r) in rects.enumerated() {
            let pl = placement.places[k]
            for i in r.first..<(r.first + r.count) {
                let texel = UVPacking.transform(uvs[i] - r.lo, extent: r.hi - r.lo, rotation: pl.rotation) * placement.scale + pl.offset
                uvs[i] = SIMD2(texel.x / Float(size), 1 - texel.y / Float(size))
            }
        }
        mesh.uvs = uvs
        mesh.faceUVs = faceUVs
        return charts
    }

    /// Small charts (≤ `maxFaces`) join a neighbouring chart when the union still projects without folding
    /// (each small chart costs a margin all around it in the atlas).
    static func mergeSmall(_ m: PolyMesh, _ input: [[Int32]], maxFaces: Int) -> [[Int32]] {
        var members = input
        var owner = [Int32](repeating: -1, count: m.faces.count)
        for (c, fs) in members.enumerated() { for f in fs { owner[Int(f)] = Int32(c) } }
        var edgeFaces: [UInt64: [Int32]] = [:]
        for (f, q) in m.faces.enumerated() {
            let n = PolyMesh.corners(q)
            for k in 0..<n { let a = q[k], b = q[(k + 1) % n]; edgeFaces[UInt64(UInt32(min(a, b))) << 32 | UInt64(UInt32(max(a, b))), default: []].append(Int32(f)) }
        }
        var faceAdj = [[Int32]](repeating: [], count: m.faces.count)
        for (_, fs) in edgeFaces where fs.count == 2 { faceAdj[Int(fs[0])].append(fs[1]); faceAdj[Int(fs[1])].append(fs[0]) }
        let small = members.indices.filter { members[$0].count <= maxFaces }.sorted { members[$0].count < members[$1].count }
        for c in small where !members[c].isEmpty && members[c].count <= maxFaces {
            // neighbouring charts, by shared edges
            var shared: [Int32: Int] = [:]
            for f in members[c] { for g in faceAdj[Int(f)] where owner[Int(g)] != Int32(c) { shared[owner[Int(g)], default: 0] += 1 } }
            for (d, _) in shared.sorted(by: { $0.value > $1.value || ($0.value == $1.value && $0.key < $1.key) }) {
                let union = members[Int(d)] + members[c]
                if folds(m, union) { continue }
                for f in members[c] { owner[Int(f)] = d }
                members[Int(d)] = union
                members[c] = []
                break
            }
        }
        return members.filter { !$0.isEmpty }
    }

    /// A face most of whose edges border another chart moves there (if its normal fits that chart's cone):
    /// greedy growth leaves saw-tooth borders, which waste the atlas and lengthen the seams.
    static func smoothBoundaries(_ m: PolyMesh, _ chart: inout [Int32], cosCone: Float, passes: Int = 4) {
        let adj = faceAdjacency(m)
        let normals = m.faces.map { faceNormal(m, $0) }
        for _ in 0..<passes {
            var sums = [SIMD3<Float>](repeating: .zero, count: Int((chart.max() ?? -1) + 1))
            for (f, c) in chart.enumerated() { sums[Int(c)] += normals[f] }
            var moved = 0
            for f in chart.indices {
                var count: [Int32: Int] = [:]
                for g in adj[f] { count[chart[Int(g)], default: 0] += 1 }
                guard let (d, k) = count.max(by: { $0.value < $1.value || ($0.value == $1.value && $0.key > $1.key) }), d != chart[f],
                      k * 2 > adj[f].count, (count[chart[f]] ?? 0) < k else { continue }
                let mean = simd_normalize(sums[Int(d)] + normals[f])
                guard simd_dot(simd_normalize(normals[f]), mean) >= cosCone else { continue }
                sums[Int(chart[f])] -= normals[f]; sums[Int(d)] += normals[f]
                chart[f] = d; moved += 1
            }
            if moved == 0 { break }
        }
    }

    static func faceAdjacency(_ m: PolyMesh) -> [[Int32]] {
        var edgeFace: [UInt64: Int32] = [:]
        var adj = [[Int32]](repeating: [], count: m.faces.count)
        for (f, q) in m.faces.enumerated() {
            let n = PolyMesh.corners(q)
            for k in 0..<n {
                let a = q[k], b = q[(k + 1) % n]
                let key = UInt64(UInt32(min(a, b))) << 32 | UInt64(UInt32(max(a, b)))
                if let g = edgeFace[key] { adj[f].append(g); adj[Int(g)].append(Int32(f)) } else { edgeFace[key] = Int32(f) }
            }
        }
        return adj
    }

    /// Two connected halves grown at once (breadth first) from the two faces farthest apart.
    static func bisect(_ m: PolyMesh, _ faces: [Int32], _ adj: [[Int32]]) -> [[Int32]] {
        let c = faces.map { centroid(m, m.faces[Int($0)]) }
        var a = 0, b = 0, d = Float(-1)
        for i in faces.indices where simd_length_squared(c[i] - c[0]) > d { d = simd_length_squared(c[i] - c[0]); a = i }
        d = -1
        for i in faces.indices where simd_length_squared(c[i] - c[a]) > d { d = simd_length_squared(c[i] - c[a]); b = i }
        var side: [Int32: Int] = [:]
        for f in faces { side[f] = -1 }
        var queue: [(Int32, Int)] = [(faces[a], 0), (faces[b], 1)]
        side[faces[a]] = 0; side[faces[b]] = 1
        var head = 0
        while head < queue.count {
            let (f, s) = queue[head]; head += 1
            for g in adj[Int(f)] where side[g] == -1 { side[g] = s; queue.append((g, s)) }
        }
        var out: [[Int32]] = [[], []]
        for f in faces { out[max(0, side[f]!)].append(f) }
        return out
    }

    /// Projected area / convex-hull area of a chart on its mean plane.
    static func fillRatio(_ m: PolyMesh, _ faces: [Int32]) -> Float {
        var n = SIMD3<Float>.zero
        for f in faces { n += faceNormal(m, m.faces[Int(f)]) }
        guard simd_length(n) > 0 else { return 1 }
        n = simd_normalize(n)
        let t = simd_normalize(abs(n.x) < 0.9 ? simd_cross(n, SIMD3(1, 0, 0)) : simd_cross(n, SIMD3(0, 1, 0))), b = simd_cross(n, t)
        var pts: [SIMD2<Float>] = [], area: Float = 0
        for f in faces {
            area += simd_dot(faceNormal(m, m.faces[Int(f)]), n)
            let q = m.faces[Int(f)]
            for k in 0..<PolyMesh.corners(q) { let v = m.positions[Int(q[k])]; pts.append(SIMD2(simd_dot(v, t), simd_dot(v, b))) }
        }
        // monotone chain
        pts.sort { $0.x < $1.x || ($0.x == $1.x && $0.y < $1.y) }
        func cross(_ o: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float { (a - o).x * (b - o).y - (a - o).y * (b - o).x }
        var hull: [SIMD2<Float>] = []
        for p in pts { while hull.count >= 2 && cross(hull[hull.count - 2], hull[hull.count - 1], p) <= 0 { hull.removeLast() }; hull.append(p) }
        let lower = hull.count + 1
        for p in pts.reversed() { while hull.count >= lower && cross(hull[hull.count - 2], hull[hull.count - 1], p) <= 0 { hull.removeLast() }; hull.append(p) }
        var h: Float = 0
        for i in 0..<(hull.count - 1) { h += hull[i].x * hull[i + 1].y - hull[i + 1].x * hull[i].y }
        return h > 0 ? area / (h / 2) : 1
    }

    static func centroid(_ m: PolyMesh, _ q: SIMD4<Int32>) -> SIMD3<Float> {
        var c = SIMD3<Float>.zero
        for k in 0..<PolyMesh.corners(q) { c += m.positions[Int(q[k])] }
        return c / Float(PolyMesh.corners(q))
    }

    /// Projected on the chart's mean plane: is a face reversed, or do two faces cover the same spot?
    static func folds(_ m: PolyMesh, _ faces: [Int32]) -> Bool {
        var n = SIMD3<Float>.zero
        for f in faces { n += faceNormal(m, m.faces[Int(f)]) }
        guard simd_length(n) > 0 else { return true }
        n = simd_normalize(n)
        let t = simd_normalize(abs(n.x) < 0.9 ? simd_cross(n, SIMD3(1, 0, 0)) : simd_cross(n, SIMD3(0, 1, 0))), b = simd_cross(n, t)
        // projected triangles with their position indices
        var tris: [(p: [SIMD2<Float>], v: [Int32])] = []
        for f in faces {
            let q = m.faces[Int(f)]
            let parts: [[Int]] = q.w >= 0 ? [[0, 1, 2], [0, 2, 3]] : [[0, 1, 2]]
            for part in parts {
                let v = part.map { q[$0] }
                let p = v.map { i -> SIMD2<Float> in let x = m.positions[Int(i)]; return SIMD2(simd_dot(x, t), simd_dot(x, b)) }
                if (p[1] - p[0]).x * (p[2] - p[0]).y - (p[1] - p[0]).y * (p[2] - p[0]).x <= 0 { return true }
                tris.append((p, v))
            }
        }
        // exact overlap test between triangles, through a uniform grid of their boxes
        var lo = SIMD2<Float>(repeating: .infinity), hi = -lo, mean: Float = 0
        for t in tris { for p in t.p { lo = simd_min(lo, p); hi = simd_max(hi, p) }; mean += simd_length(t.p[1] - t.p[0]) }
        let cell = max(mean / Float(max(1, tris.count)), 1e-9)
        let gx = min(4096, Int((hi.x - lo.x) / cell) + 1), gy = min(4096, Int((hi.y - lo.y) / cell) + 1)
        let cw = SIMD2(max((hi.x - lo.x) / Float(gx), 1e-12), max((hi.y - lo.y) / Float(gy), 1e-12))
        var grid: [Int: [Int32]] = [:]
        for (i, t) in tris.enumerated() {
            let tl = simd_min(t.p[0], simd_min(t.p[1], t.p[2])), th = simd_max(t.p[0], simd_max(t.p[1], t.p[2]))
            let x0 = min(gx - 1, Int((tl.x - lo.x) / cw.x)), x1 = min(gx - 1, Int((th.x - lo.x) / cw.x))
            let y0 = min(gy - 1, Int((tl.y - lo.y) / cw.y)), y1 = min(gy - 1, Int((th.y - lo.y) / cw.y))
            for y in y0...y1 { for x in x0...x1 {
                let key = y * gx + x
                for j in grid[key] ?? [] where overlap2D(tris[Int(j)], t) { return true }
                grid[key, default: []].append(Int32(i))
            } }
        }
        return false
    }

    /// Do two positively oriented triangles overlap (beyond shared corners and edges)?
    static func overlap2D(_ a: (p: [SIMD2<Float>], v: [Int32]), _ b: (p: [SIMD2<Float>], v: [Int32])) -> Bool {
        func cross(_ o: SIMD2<Float>, _ x: SIMD2<Float>, _ y: SIMD2<Float>) -> Float { (x - o).x * (y - o).y - (x - o).y * (y - o).x }
        let tl = simd_max(simd_min(a.p[0], simd_min(a.p[1], a.p[2])), simd_min(b.p[0], simd_min(b.p[1], b.p[2])))
        let th = simd_min(simd_max(a.p[0], simd_max(a.p[1], a.p[2])), simd_max(b.p[0], simd_max(b.p[1], b.p[2])))
        guard tl.x < th.x, tl.y < th.y else { return false }
        // proper edge crossings (edges sharing an end never count)
        for i in 0..<3 { for j in 0..<3 {
            let a0 = a.v[i], a1 = a.v[(i + 1) % 3], b0 = b.v[j], b1 = b.v[(j + 1) % 3]
            if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 { continue }
            let p = a.p[i], q = a.p[(i + 1) % 3], r = b.p[j], s = b.p[(j + 1) % 3]
            let d1 = cross(p, q, r), d2 = cross(p, q, s), d3 = cross(r, s, p), d4 = cross(r, s, q)
            if ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)) { return true }
        } }
        // a corner strictly inside the other triangle
        func inside(_ x: SIMD2<Float>, _ t: [SIMD2<Float>]) -> Bool { cross(t[0], t[1], x) > 0 && cross(t[1], t[2], x) > 0 && cross(t[2], t[0], x) > 0 }
        for k in 0..<3 where !b.v.contains(a.v[k]) && inside(a.p[k], b.p) { return true }
        for k in 0..<3 where !a.v.contains(b.v[k]) && inside(b.p[k], a.p) { return true }
        // same three corners → the same triangle twice
        return Set(a.v) == Set(b.v)
    }

    static func faceNormal(_ m: PolyMesh, _ q: SIMD4<Int32>) -> SIMD3<Float> {
        let p0 = m.positions[Int(q.x)], p1 = m.positions[Int(q.y)], p2 = m.positions[Int(q.z)]
        return q.w >= 0 ? simd_cross(p2 - p0, m.positions[Int(q.w)] - p1) / 2 : simd_cross(p1 - p0, p2 - p0) / 2
    }

    /// Region growing: a face joins the chart of a neighbour when its normal stays within the cone of the chart's
    /// running mean normal; the cheapest (most aligned) face first. Returns the chart of every face.
    static func segment(_ m: PolyMesh, cosCone: Float, subset: [Int32]? = nil) -> [Int32] {
        let nf = m.faces.count
        let normals = m.faces.map { faceNormal(m, $0) }
        let unit = normals.map { simd_length($0) > 0 ? simd_normalize($0) : SIMD3<Float>(0, 0, 1) }
        // face adjacency through shared edges
        var edgeFace: [UInt64: Int32] = [:]
        var adj = [[Int32]](repeating: [], count: nf)
        for (f, q) in m.faces.enumerated() {
            let n = PolyMesh.corners(q)
            for k in 0..<n {
                let a = q[k], b = q[(k + 1) % n]
                let key = UInt64(UInt32(min(a, b))) << 32 | UInt64(UInt32(max(a, b)))
                if let g = edgeFace[key] { adj[f].append(g); adj[Int(g)].append(Int32(f)) } else { edgeFace[key] = Int32(f) }
            }
        }
        var chart = [Int32](repeating: -1, count: nf)
        if let subset {
            chart = [Int32](repeating: -2, count: nf)       // -2: not ours, never joins
            for f in subset { chart[Int(f)] = -1 }
        }
        var next: Int32 = 0
        for seed in 0..<nf where chart[seed] == -1 {
            var sum = normals[seed], mean = unit[seed]
            chart[seed] = next
            var frontier = adj[seed].filter { chart[Int($0)] == -1 }.map { (f: $0, cost: 1 - simd_dot(unit[Int($0)], mean)) }
            while !frontier.isEmpty {
                // cheapest candidate (fronts are small: a linear scan is fine)
                var bi = 0
                for i in 1..<frontier.count where frontier[i].cost < frontier[bi].cost { bi = i }
                frontier.swapAt(bi, frontier.count - 1)
                let f = Int(frontier.removeLast().f)
                // within the cone of the running mean and of the seed: the mean stays near the seed, so the
                // projection on the mean plane keeps every face the right way up
                guard chart[f] == -1, simd_dot(unit[f], mean) >= cosCone, simd_dot(unit[f], unit[seed]) >= cosCone else { continue }
                let s2 = sum + normals[f], m2 = simd_normalize(s2)
                chart[f] = next
                sum = s2; mean = m2
                for g in adj[f] where chart[Int(g)] == -1 { frontier.append((g, 1 - simd_dot(unit[Int(g)], mean))) }
            }
            next += 1
        }
        return chart
    }

    /// Utilisation, overlaps (rasterised at `size`) and texel-density spread of `mesh`'s UVs.
    public static func measure(_ mesh: PolyMesh, size: Int, charts: Int = 0) -> Report {
        var r = Report()
        r.charts = charts
        guard !mesh.faceUVs.isEmpty else { return r }
        var cover = [UInt8](repeating: 0, count: size * size)
        var dens: [(d: Double, w: Double)] = []
        for (f, q) in mesh.faces.enumerated() {
            let u = mesh.faceUVs[f]
            let tris: [(Int, Int, Int)] = q.w >= 0 ? [(0, 1, 2), (0, 2, 3)] : [(0, 1, 2)]
            for (a, b, c) in tris {
                let ta = mesh.uvs[Int(u[a])] * Float(size), tb = mesh.uvs[Int(u[b])] * Float(size), tc = mesh.uvs[Int(u[c])] * Float(size)
                let uvArea = abs((tb - ta).x * (tc - ta).y - (tb - ta).y * (tc - ta).x) / 2
                let pa = mesh.positions[Int(q[a])], pb = mesh.positions[Int(q[b])], pc = mesh.positions[Int(q[c])]
                let area = simd_length(simd_cross(pb - pa, pc - pa)) / 2
                if area > 0 { dens.append((Double((uvArea / area).squareRoot()), Double(area))) }
                rasterize(ta, tb, tc, size: size) { i in if cover[i] < 255 { cover[i] += 1 } }
            }
        }
        r.utilisation = Double(cover.filter { $0 > 0 }.count) / Double(size * size)
        r.overlaps = cover.filter { $0 > 1 }.count
        let wsum = dens.reduce(0) { $0 + $1.w }, mean = dens.reduce(0) { $0 + $1.d * $1.w } / max(wsum, 1e-30)
        let varw = dens.reduce(0) { $0 + $1.w * ($1.d - mean) * ($1.d - mean) } / max(wsum, 1e-30)
        r.densitySpread = varw.squareRoot() / max(mean, 1e-30)
        return r
    }

    /// Texels whose centre is strictly inside the triangle (texel coordinates, y down).
    public static func rasterize(_ a: SIMD2<Float>, _ b: SIMD2<Float>, _ c: SIMD2<Float>, size: Int, _ body: (Int) -> Void) {
        let lo = simd_max(simd_min(a, simd_min(b, c)).rounded(.down), .zero)
        let hi = simd_min(simd_max(a, simd_max(b, c)).rounded(.up), SIMD2(repeating: Float(size - 1)))
        let area = (b - a).x * (c - a).y - (b - a).y * (c - a).x
        guard abs(area) > 1e-12, lo.x <= hi.x, lo.y <= hi.y else { return }
        for y in Int(lo.y)...Int(hi.y) { for x in Int(lo.x)...Int(hi.x) {
            let p = SIMD2(Float(x) + 0.5, Float(y) + 0.5)
            func e(_ u: SIMD2<Float>, _ v: SIMD2<Float>) -> Float { ((v - u).x * (p - u).y - (v - u).y * (p - u).x) / area }
            let w0 = e(b, c), w1 = e(c, a), w2 = e(a, b)
            if w0 > 0 && w1 > 0 && w2 > 0 { body(y * size + x) }
        } }
    }
}
