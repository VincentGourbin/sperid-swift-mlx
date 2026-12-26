// MeshToolsTests.swift - BVH, audit and distance metrics on exact synthetic meshes (weight-free)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd
import Testing
@testable import IdolCore

@Suite("MeshTools")
struct MeshToolsTests {
    /// A closed latitude-longitude sphere: quads, triangle fans at the poles, counter-clockwise from outside.
    static func sphere(radius: Float = 1, rings: Int = 24, segments: Int = 48, bump: ((SIMD3<Float>) -> Float)? = nil) -> PolyMesh {
        var m = PolyMesh()
        func point(_ d: SIMD3<Float>) -> SIMD3<Float> { d * (radius + (bump?(d) ?? 0)) }
        m.positions.append(point(SIMD3(0, 0, 1)))
        for r in 1..<rings {
            let th = Float.pi * Float(r) / Float(rings)
            for s in 0..<segments {
                let ph = 2 * Float.pi * Float(s) / Float(segments)
                m.positions.append(point(SIMD3(sin(th) * cos(ph), sin(th) * sin(ph), cos(th))))
            }
        }
        m.positions.append(point(SIMD3(0, 0, -1)))
        let south = Int32(m.positions.count - 1)
        func v(_ r: Int, _ s: Int) -> Int32 { Int32(1 + (r - 1) * segments + (s % segments)) }
        for s in 0..<segments { m.faces.append(SIMD4(0, v(1, s), v(1, s + 1), -1)) }
        for r in 1..<(rings - 1) {
            for s in 0..<segments { m.faces.append(SIMD4(v(r, s), v(r + 1, s), v(r + 1, s + 1), v(r, s + 1))) }
        }
        for s in 0..<segments { m.faces.append(SIMD4(south, v(rings - 1, s + 1), v(rings - 1, s), -1)) }
        return m
    }

    /// A unit sphere made of a subdivided cube's quads (valence 3 at the eight corners, 4 elsewhere).
    static func cubeSphere(n: Int, bump: ((SIMD3<Float>) -> Float)? = nil) -> PolyMesh {
        var m = PolyMesh()
        var index: [SIMD3<Int32>: Int32] = [:]
        func vertex(_ g: SIMD3<Int32>) -> Int32 {
            if let i = index[g] { return i }
            let d = simd_normalize(SIMD3<Float>(g) / Float(n) * 2 - 1)
            m.positions.append(d * (1 + (bump?(d) ?? 0)))
            index[g] = Int32(m.positions.count - 1)
            return index[g]!
        }
        // each face: axis, side; corners walk counter-clockwise seen from outside
        for axis in 0..<3 {
            for side in [Int32(0), Int32(n)] {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3)
                for i in 0..<Int32(n) { for j in 0..<Int32(n) {
                    func g(_ a: Int32, _ b: Int32) -> SIMD3<Int32> { var p = SIMD3<Int32>(); p[axis] = side; p[u] = a; p[v] = b; return p }
                    var q = SIMD4(vertex(g(i, j)), vertex(g(i + 1, j)), vertex(g(i + 1, j + 1)), vertex(g(i, j + 1)))
                    if side == 0 { q = SIMD4(q.w, q.z, q.y, q.x) }
                    m.faces.append(q)
                } }
            }
        }
        return m
    }

    @Test func sphereIsClosedAndOutward() {
        let c = Self.cubeSphere(n: 8)
        let ca = MeshAudit.measure(c)
        #expect(ca.boundaryEdges == 0 && ca.nonManifoldEdges == 0 && ca.shells == 1 && c.quadCount == 384)
        let f0 = c.faces[0], cp = c.positions
        #expect(simd_dot(simd_cross(cp[Int(f0.z)] - cp[Int(f0.x)], cp[Int(f0.w)] - cp[Int(f0.y)]), cp[Int(f0.x)]) > 0)
        let m = Self.sphere()
        let a = MeshAudit.measure(m)
        #expect(a.boundaryEdges == 0 && a.nonManifoldEdges == 0 && a.shells == 1 && a.selfIntersections == 0)
        #expect(a.quads == 24 * 48 - 2 * 48 && a.degenerate == 0)
        // outward: the first quad's normal points away from the centre
        let f = m.faces[48], p = m.positions
        let n = simd_cross(p[Int(f.z)] - p[Int(f.x)], p[Int(f.w)] - p[Int(f.y)])
        #expect(simd_dot(n, p[Int(f.x)]) > 0)
    }

    @Test func bvhRayAndClosestAreExact() {
        let m = Self.sphere(radius: 2)
        let bvh = m.bvh()
        let hit = bvh.raycast(SIMD3(0.01, 0.02, 10), SIMD3(0, 0, -1))
        #expect(hit != nil)
        #expect(abs((hit?.distance ?? 0) - 8) < 0.01)
        let near = bvh.closest(to: SIMD3(0, 0, 0.5))
        #expect(abs((near?.distance ?? 0) - 1.5) < 0.01)
        #expect(bvh.raycast(SIMD3(5, 5, 5), SIMD3(1, 0, 0)) == nil)
        #expect(bvh.closest(to: SIMD3(0, 0, 10), maxDistance: 1) == nil)
        // brute force agrees on random points
        for k in 0..<50 {
            let q = SIMD3<Float>(sin(Float(k)), cos(Float(k) * 1.7), sin(Float(k) * 0.3)) * 3
            var best = Float.infinity
            for t in bvh.triangles {
                let (c, _) = MeshBVH.closestOnTriangle(q, bvh.positions[Int(t.x)], bvh.positions[Int(t.y)], bvh.positions[Int(t.z)])
                best = min(best, simd_length(c - q))
            }
            #expect(abs((bvh.closest(to: q)?.distance ?? -1) - best) < 1e-5)
        }
    }

    @Test func crossingTrianglesAreCounted() {
        var m = PolyMesh()
        m.positions = [SIMD3(-1, -1, 0), SIMD3(1, -1, 0), SIMD3(0, 1, 0), SIMD3(0, 0, -1), SIMD3(0.2, 0, 1), SIMD3(-0.2, 0.1, 1)]
        m.faces = [SIMD4(0, 1, 2, -1), SIMD4(3, 4, 5, -1)]
        #expect(MeshAudit.measure(m).selfIntersections == 1)
        m.positions[3].z = 0.5   // lifted above the plane: no crossing
        #expect(MeshAudit.measure(m).selfIntersections == 0)
    }

    @Test func distanceToAScaledCopyIsTheGap() {
        let a = Self.sphere(radius: 1), b = Self.sphere(radius: 1.02)
        let audit = MeshAudit.measure(b, reference: a, samples: 4000)
        // diagonal of the unit sphere's box = 2√3; a 0.02 gap ≈ 0.577 % of it (facets lower it slightly)
        #expect(abs(audit.distanceMean - 0.577) < 0.05)
        #expect(audit.distanceMax < 0.7 && audit.flipped == 0)
        var inverted = b
        inverted.faces = b.faces.map { $0.w >= 0 ? SIMD4($0.w, $0.z, $0.y, $0.x) : SIMD4($0.z, $0.y, $0.x, -1) }
        #expect(MeshAudit.measure(inverted, reference: a, samples: 1000).flipped == inverted.triangleCount)
    }

    @Test func lowPolyReachesItsTargetAndStaysClose() {
        let dense = Self.cubeSphere(n: 48)                         // 6·48² quads ≈ 28 k triangles, like surface nets
        let low = LowPoly.decimate(dense, targetTriangles: 2000)
        #expect(low.triangleCount == 2000)
        let a = MeshAudit.measure(low, reference: dense, samples: 4000)
        #expect(a.boundaryEdges == 0 && a.nonManifoldEdges == 0 && a.shells == 1 && a.selfIntersections == 0)
        #expect(a.flipped == 0 && a.slivers == 0)
        #expect(a.distanceMax < 0.5)
        #expect(low.normals.count == low.positions.count)
    }

    @Test func atlasHasNoOverlapAndEvenDensity() {
        var m = LowPoly.decimate(Self.cubeSphere(n: 32, bump: { 0.05 * sin(9 * $0.x) * cos(7 * $0.y) }), targetTriangles: 4000)
        let charts = UVAtlas.unwrap(&m, options: .init(size: 1024))
        #expect(m.faceUVs.count == m.faces.count && charts.count == m.faces.count)
        #expect(m.uvs.allSatisfy { $0.x >= 0 && $0.x <= 1 && $0.y >= 0 && $0.y <= 1 })
        let r = UVAtlas.measure(m, size: 1024)
        #expect(r.overlaps == 0)
        #expect(r.utilisation > 0.45)
        #expect(r.densitySpread < 0.15)
        // a UV seam never duplicates a position
        #expect(m.positions.count == LowPoly.decimate(Self.cubeSphere(n: 32, bump: { 0.05 * sin(9 * $0.x) * cos(7 * $0.y) }), targetTriangles: 4000).positions.count)
    }

    /// The normal map, decoded the way a renderer does (interpolated tangent frame, OpenGL green = +v), gives
    /// back the dense surface's normals on a low mesh; a wrong sign or channel would show as a large angle.
    @Test func normalMapRestoresTheDenseNormals() {
        let bump: (SIMD3<Float>) -> Float = { 0.06 * sin(8 * $0.x) * sin(8 * $0.y) * sin(8 * $0.z) }
        var dense = Self.cubeSphere(n: 64, bump: bump)
        dense.computeNormals()
        var low = LowPoly.decimate(dense, targetTriangles: 600)
        UVAtlas.unwrap(&low, options: .init(size: 512))
        TextureBake.bake(&low, dense: dense, cloud: nil, options: .init(size: 512, rayPercent: 5))
        guard let map = low.normalMap else { Issue.record("no normal map"); return }
        let bvh = dense.bvh()
        var withMap: Float = 0, without: Float = 0, n = 0
        for (f, q) in low.faces.enumerated() {
            let u = low.faceUVs[f]
            let w = SIMD3<Float>(0.3, 0.3, 0.4)
            var p = SIMD3<Float>.zero, nn = p, t = SIMD4<Float>.zero, uv = SIMD2<Float>.zero
            for k in 0..<3 {
                p += w[k] * low.positions[Int(q[k])]; nn += w[k] * low.normals[Int(q[k])]
                t += w[k] * low.tangents[Int(u[k])]; uv += w[k] * low.uvs[Int(u[k])]
            }
            nn = simd_normalize(nn)
            let tg = simd_normalize(SIMD3(t.x, t.y, t.z) - nn * simd_dot(nn, SIMD3(t.x, t.y, t.z)))
            let bt = (t.w < 0 ? -1 : 1) * simd_cross(nn, tg)
            let px = min(511, Int(uv.x * 512)), py = min(511, Int((1 - uv.y) * 512))
            let o = 4 * (py * 512 + px)
            let c = SIMD3<Float>(Float(map.pixels[o]), Float(map.pixels[o + 1]), Float(map.pixels[o + 2])) / 255 * 2 - 1
            let world = simd_normalize(c.x * tg + c.y * bt + c.z * nn)
            guard let h = bvh.closest(to: p) else { continue }
            let tri = bvh.triangles[h.triangle]
            let truth = simd_normalize(h.bary.x * dense.normals[Int(tri.x)] + h.bary.y * dense.normals[Int(tri.y)] + h.bary.z * dense.normals[Int(tri.z)])
            withMap += acos(min(1, simd_dot(world, truth))); without += acos(min(1, simd_dot(nn, truth))); n += 1
        }
        let a = withMap / Float(n) * 180 / .pi, b = without / Float(n) * 180 / .pi
        #expect(a < 5)
        #expect(a < 0.5 * b)
    }

    @Test func texturedWritersAreWellFormed() throws {
        var low = LowPoly.decimate(Self.cubeSphere(n: 16), targetTriangles: 300)
        UVAtlas.unwrap(&low, options: .init(size: 128))
        TextureBake.bake(&low, dense: Self.cubeSphere(n: 16), cloud: nil, options: .init(size: 128))
        let d = try TexturedGLBWriter.data(low)
        func u32(_ o: Int) -> Int { Int(d.subdata(in: o..<(o + 4)).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }) }
        #expect(u32(0) == 0x4654_6C67 && u32(8) == d.count)
        let json = try JSONSerialization.jsonObject(with: d.subdata(in: 20..<(20 + u32(12)))) as! [String: Any]
        #expect((json["images"] as! [Any]).count == 2)
        let acc = json["accessors"] as! [[String: Any]]
        #expect(acc[0]["count"] as! Int == low.uvs.count && acc[4]["count"] as! Int == 3 * low.triangleCount)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("idol-obj-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try OBJWriter.write(low, to: dir.appendingPathComponent("m.obj"))
        let obj = try String(contentsOf: dir.appendingPathComponent("m.obj"), encoding: .utf8)
        #expect(obj.components(separatedBy: "\nv ").count - 1 == low.positions.count)
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("m_normal.png").path))
        try TexturedUSDZWriter.write(low, to: dir.appendingPathComponent("m.usdz"))
        #expect(try Data(contentsOf: dir.appendingPathComponent("m.usdz")).count > 1000)
    }

    /// The normal map is data: its PNG carries no sRGB chunk (a reader that trusts it would decode the vectors as
    /// colour — tilted normals, dark patches that change from chart to chart); the colour map keeps sRGB.
    @Test func normalMapPNGIsNotTaggedSRGB() throws {
        let img = RGBAImage(width: 4, height: 4, pixels: [UInt8](repeating: 128, count: 64))
        func chunks(_ d: Data) -> Set<String> {
            var out: Set<String> = [], o = 8
            while o + 8 <= d.count {
                let len = Int(d[o]) << 24 | Int(d[o + 1]) << 16 | Int(d[o + 2]) << 8 | Int(d[o + 3])
                out.insert(String(decoding: d[(o + 4)..<(o + 8)], as: UTF8.self)); o += 12 + len
            }
            return out
        }
        #expect(!chunks(try img.pngData(linear: true)).contains("sRGB"))
        #expect(chunks(try img.pngData()).contains("sRGB"))
    }

    /// The default USDZ mesh: decimated to its target, unwrapped, both maps baked.
    @Test func arMeshIsLightAndTextured() {
        let dense = Self.cubeSphere(n: 32, bump: { 0.03 * sin(5 * $0.y) })
        let m = ARMesh.make(nil, dense: dense, options: .init(triangles: 800, textureSize: 128))
        #expect(m.triangleCount <= 800 && m.triangleCount > 600)
        #expect(m.faceUVs.count == m.faces.count && m.baseColor?.width == 128 && m.normalMap?.width == 128)
    }

    @Test func quadRemeshIsAllQuadsClosedAndRegular() {
        let dense = Self.cubeSphere(n: 64, bump: { 0.05 * sin(6 * $0.x) * cos(5 * $0.z) })
        let q = QuadRemesh.remesh(dense, options: .init(quads: 3000))
        let a = MeshAudit.measure(q, reference: dense, samples: 4000)
        #expect(a.quads == a.faces && a.faces > 2000 && a.faces < 4500)
        #expect(a.boundaryEdges == 0 && a.nonManifoldEdges == 0 && a.shells == 1 && a.selfIntersections == 0)
        #expect(a.valence4Share > 0.8)
        #expect(a.distanceP95 < 0.5 && a.flipped == 0)
    }

    /// Two neighbouring vertices pushed through the far side: the repair takes the crossings out and moves little else.
    @Test func untangleRemovesCrossingsLocally() {
        var m = Self.cubeSphere(n: 16)
        let before = m.positions
        for i in 0..<2 { m.positions[i] = -1.1 * m.positions[i] }
        #expect(MeshAudit.measure(m).selfIntersections > 0)
        m.untangle()
        #expect(MeshAudit.measure(m).selfIntersections == 0)
        let moved = zip(m.positions, before).filter { simd_distance($0, $1) > 1e-6 }.count
        #expect(moved < before.count / 3, "\(moved) of \(before.count) vertices moved")
    }

    /// An egg-shaped shell of Gaussians with a nose in front (+y) and a tail behind (−y); each "generation" is
    /// opaque where its camera looks and haze, without its appendage, on the other side.
    static func halfSeen(front: Bool, turn: Float = 0, scale: Float = 1, shift: SIMD3<Float> = .zero, gray: Float) -> GaussianCloud {
        var c = GaussianCloud(xyz: [], featuresDC: [], scaling: [], rotation: [], opacity: [])
        func add(_ p: SIMD3<Float>, _ o: Float) {
            let q = SIMD3(cos(turn) * p.x - sin(turn) * p.y, sin(turn) * p.x + cos(turn) * p.y, p.z) * scale + shift
            c.xyz += [q.x, q.y, q.z]; c.scaling += [0.02, 0.02, 0.02].map { $0 * scale }; c.rotation += [1, 0, 0, 0]
            let f = (gray - 0.5) / MeshExtraction.shC0
            c.featuresDC += [f, f, f]; c.opacity.append(o)
        }
        for p in sphere(radius: 1, rings: 32, segments: 64).positions {
            let y = front ? p.y : -p.y
            add(SIMD3(0.28 * p.x, 0.18 * p.y, 0.4 * p.z), y > -0.1 ? 0.9 : 0.3)
        }
        for p in sphere(radius: 0.07, rings: 16, segments: 32).positions {
            add(p + (front ? SIMD3(0, 0.2, 0.1) : SIMD3(0.05, -0.2, -0.2)), 0.9)
        }
        return c
    }

    @Test func fusionRegistersTheBackAndKeepsBothSides() throws {
        // the front camera looks from +y (yaw 0); the back generation comes turned, smaller, shifted and darker
        let front = Self.halfSeen(front: true, gray: 0.6)
        let back = Self.halfSeen(front: false, turn: .pi + 0.1, scale: 0.9, shift: SIMD3(0.02, -0.01, 0.03), gray: 0.5)
        let camera = CameraPose(yaw: 0, pitch: 0, radius: 2, fov: 40)
        let r = try #require(SplatFusion.fuse(front: front, camera: camera, back: back, backCamera: camera, cells: 40))
        #expect(r.report.isReliable, "\(r.report)")
        #expect(abs(r.report.scale - 1 / 0.9) < 0.03, "\(r.report)")
        #expect(simd_reduce_max(simd_abs(r.report.gain - 1.2)) < 0.06, "\(r.report)")
        func opaque(near p: SIMD3<Float>) -> Int { (0..<r.cloud.count).count { r.cloud.opacity[$0] > 0.8 && simd_distance(r.cloud.position($0), p) < 0.07 } }
        #expect(opaque(near: SIMD3(0, 0.27, 0.1)) > 50, "the nose, from the front")
        let behind = (0..<r.cloud.count).filter { r.cloud.opacity[$0] > 0.8 && r.cloud.position($0).y < -0.2 }.map { r.cloud.position($0) }
        let tail = behind.reduce(.zero, +) / Float(max(1, behind.count))
        // placed to a cell of the grids compared (0.02), depth being the loosest
        #expect(behind.count > 60 && simd_reduce_max(simd_abs(tail - SIMD3(0.05, -0.235, -0.2))) < 0.025, "the tail, from the back: \(behind.count) at \(tail), \(r.report)")
        // the front side is the front generation, untouched
        let kept = Set((0..<front.count).filter { front.position($0).y > 0.1 }.map { front.position($0) })
        #expect(kept.isSubset(of: Set((0..<r.cloud.count).map { r.cloud.position($0) })))
        let mesh = MeshExtraction.extract(r.cloud, options: .init(resolution: 48))
        #expect(MeshAudit.measure(PolyMesh(mesh)).shells == 1)
    }

    @Test func fusionReportsTwoDifferentObjects() throws {
        let camera = CameraPose(yaw: 0, pitch: 0, radius: 2, fov: 40)
        var other = Self.halfSeen(front: false, gray: 0.5)
        for i in 0..<other.count { other.xyz[3 * i + 2] *= 0.25 }
        let r = try #require(SplatFusion.fuse(front: Self.halfSeen(front: true, gray: 0.5), camera: camera, back: other,
                                              backCamera: CameraPose(yaw: .pi, pitch: 0, radius: 2, fov: 40), cells: 32))
        #expect(!r.report.isReliable, "\(r.report)")
    }

    /// A haze of random density: averaged where every Gaussian is faint, exact where one is opaque.
    @Test func hazeIsCalmedAndTheSeenPartKept() {
        var c = GaussianCloud(xyz: [], featuresDC: [], scaling: [], rotation: [], opacity: [])
        var seed: UInt64 = 7
        func random() -> Float { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return Float(seed >> 40) / Float(1 << 24) }
        for _ in 0..<6000 {
            let p = SIMD3(random() - 0.5, random() - 0.5, random() - 0.5)
            c.xyz += [p.x, p.y, p.z]; c.featuresDC += [0, 0, 0]; c.scaling += [0.01, 0.01, 0.01]; c.rotation += [1, 0, 0, 0]
            c.opacity.append(p.x > 0.2 ? 0.9 : 0.04)
        }
        let grid = OpacityField.grid(around: c, minimumOpacity: 0, cell: { $0.max() / 36 }, padding: 12)!
        let kappa = OpacityField.extinction(c, grid: grid, minimumOpacity: 0), calm = HazeField(c, grid: grid, minimumOpacity: 0).calmed(kappa)
        func spread(_ v: [Float], _ x: ClosedRange<Float>) -> (mean: Float, deviation: Float) {
            var s: [Float] = []
            for k in 0..<grid.count {
                let p = grid.position(SIMD3(Float(k % grid.dims.x), Float(k / grid.dims.x % grid.dims.y), Float(k / (grid.dims.x * grid.dims.y))))
                if x.contains(p.x), abs(p.y) < 0.3, abs(p.z) < 0.3 { s.append(v[k]) }
            }
            let m = s.reduce(0, +) / Float(s.count)
            return (m, (s.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Float(s.count)).squareRoot())
        }
        let raw = spread(kappa, -0.4 ... -0.1), out = spread(calm, -0.4 ... -0.1)
        #expect(out.deviation < 0.4 * raw.deviation && abs(out.mean - raw.mean) < 0.1 * raw.mean, "\(raw) → \(out)")
        #expect(calm.indices.allSatisfy { k in
            let x = grid.position(SIMD3(Float(k % grid.dims.x), 0, 0)).x
            return x < 0.3 || x > 0.42 || calm[k] == kappa[k] || kappa[k] == 0 || calm[k] == 0 || abs(calm[k] - kappa[k]) < 0.5 * kappa[k]
        })
    }

    /// The invented back of an object: a thick haze of faint, light Gaussians over an opaque dark core. A viewer
    /// outside sees the haze's colour; the old ±1 % slab around a surface lying inside the haze saw the core.
    @Test func hazeIsSeenFromOutside() {
        var xyz: [Float] = [], dc: [Float] = [], sc: [Float] = [], rot: [Float] = [], op: [Float] = []
        func add(_ p: SIMD3<Float>, _ rgb: Float, _ s: Float, _ o: Float) {
            xyz += [p.x, p.y, p.z]; let f = (rgb - 0.5) / MeshExtraction.shC0; dc += [f, f, f]
            sc += [s, s, s]; rot += [1, 0, 0, 0]; op += [o]
        }
        // export frame = (x, z, −y): build along object x, which stays x
        for i in 0..<400 { let t = Float(i) / 400; add(SIMD3(0.10 + 0.15 * t, 0.01 * sin(Float(i)), 0.01 * cos(Float(i))), 0.8, 0.02, 0.04) }
        for i in 0..<50 { add(SIMD3(0.10 * Float(i) / 50, 0, 0), 0.1, 0.02, 0.9) }
        let cloud = GaussianCloud(xyz: xyz, featuresDC: dc, scaling: sc, rotation: rot, opacity: op)
        let splat = SplatRayColor(cloud), scratch = SplatRayColor.Scratch(splat)
        let surface = SIMD3<Float>(0.12, 0, 0), n = SIMD3<Float>(1, 0, 0)   // where T = 0.5 lands: deep in the haze
        let outside = splat.seen(at: surface, normal: n, out: 0.5, inside: 0.1, scratch: scratch)
        let slab = splat.color(from: surface + n * 0.01, direction: -n, length: 0.02 + 0.03, scratch: scratch)
        #expect(outside.color.x > 0.7, "seen from outside: \(outside.color)")
        #expect(slab.0.x < outside.color.x)
    }

    @Test func backViewIsRegisteredAndPaintedWhereTheSplatIsHaze() {
        // a sphere of faint Gaussians (all haze) and its mesh, grey
        var mesh = Self.sphere(radius: 0.3)
        mesh.colors = Array(repeating: SIMD3(repeating: 0.5), count: mesh.positions.count)
        var xyz: [Float] = [], dc: [Float] = [], sc: [Float] = [], rot: [Float] = [], op: [Float] = []
        for p in mesh.positions {
            let o = SIMD3(p.x, -p.z, p.y)      // export → object frame
            xyz += [o.x, o.y, o.z]; dc += [0, 0, 0]; sc += [0.02, 0.02, 0.02]; rot += [1, 0, 0, 0]; op += [0.04]
        }
        let cloud = GaussianCloud(xyz: xyz, featuresDC: dc, scaling: sc, rotation: rot, opacity: op)
        // the picture: a disc on a light studio background, its left half blue, its right half red
        var img = RGBAImage(width: 256, height: 256)
        for y in 0..<256 { for x in 0..<256 {
            let inDisc = simd_length(SIMD2(Float(x) - 128, Float(y) - 120)) < 80
            let c: [UInt8] = inDisc ? (x < 128 ? [20, 40, 230] : [230, 30, 20]) : [235, 235, 235]
            img.pixels.replaceSubrange((4 * (y * 256 + x))..<(4 * (y * 256 + x) + 4), with: c + [255])
        } }
        // camera along object +y → export −z; its right is export −x
        let views = ViewProjection.prepare([ExtraView(image: img, yaw: 0, pitch: 0)], dense: mesh, cloud: cloud)
        #expect(views.count == 1)
        #expect((views.first?.iou ?? 0) > 0.9, "silhouette overlap \(views.first?.iou ?? 0)")
        ViewProjection.apply(views, to: &mesh, cloud: cloud)
        func color(near d: SIMD3<Float>) -> SIMD3<Float> {
            let i = mesh.positions.indices.max { simd_dot(simd_normalize(mesh.positions[$0]), d) < simd_dot(simd_normalize(mesh.positions[$1]), d) }!
            return mesh.colors[i]
        }
        let left = color(near: simd_normalize(SIMD3(0.5, 0, -1))), right = color(near: simd_normalize(SIMD3(-0.5, 0, -1)))
        #expect(left.z > 0.7 && left.x < 0.3, "export +x is the picture's left: \(left)")
        #expect(right.x > 0.7 && right.z < 0.3, "export −x is the picture's right: \(right)")
        #expect(simd_length(color(near: SIMD3(0, 0, 1)) - SIMD3(repeating: 0.5)) < 1e-4, "the far side keeps its colour")
    }

    @Test func backViewAPIReportsTheRegistrationAndLeavesOutputsAloneWithout() throws {
        var mesh = Self.sphere(radius: 0.3)
        mesh.colors = Array(repeating: SIMD3(repeating: 0.5), count: mesh.positions.count)
        var xyz: [Float] = [], dc: [Float] = [], sc: [Float] = [], rot: [Float] = [], op: [Float] = []
        for p in mesh.positions {
            let o = SIMD3(p.x, -p.z, p.y)
            xyz += [o.x, o.y, o.z]; dc += [0, 0, 0]; sc += [0.02, 0.02, 0.02]; rot += [1, 0, 0, 0]; op += [0.04]
        }
        let cloud = GaussianCloud(xyz: xyz, featuresDC: dc, scaling: sc, rotation: rot, opacity: op)
        var img = RGBAImage(width: 256, height: 256)
        for y in 0..<256 { for x in 0..<256 {
            let c: [UInt8] = simd_length(SIMD2(Float(x) - 128, Float(y) - 120)) < 80 ? [20, 40, 230] : [235, 235, 235]
            img.pixels.replaceSubrange((4 * (y * 256 + x))..<(4 * (y * 256 + x) + 4), with: c + [255])
        } }
        // the input camera half a turn away from the picture's: yaw π + π = the camera of the test above
        let back = BackView(image: img, camera: CameraPose(yaw: .pi, pitch: 0, radius: 1000, fov: 70))
        let r = try #require(ViewProjection.prepare(back, dense: mesh, cloud: cloud))
        #expect(r.report.overlap > 0.9 && r.report.isReliable, "\(r.report)")
        #expect(r.report.yaw == r.report.predictedYaw, "no input picture: the predicted camera")
        // an empty picture is refused
        let empty = BackView(image: RGBAImage(width: 64, height: 64, pixels: [UInt8](repeating: 255, count: 64 * 64 * 4)), camera: back.camera)
        #expect(throws: (any Error).self) { try ARMesh.dense(cloud, extraction: .init(resolution: 32), backView: empty) }
        // without a back view, the dense mesh is the plain extraction
        let options = MeshExtractionOptions(resolution: 32)
        let plain = MeshExtraction.extract(cloud, options: options), viaAPI = try ARMesh.dense(cloud, extraction: options)
        #expect(plain.positions == viaAPI.mesh.positions && plain.colors == viaAPI.mesh.colors && viaAPI.report == nil)
    }
}
