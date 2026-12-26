// LowPoly.swift - the dense splat surface reduced for real time / AR (quadric edge collapse, manifold kept)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

public enum LowPoly {
    /// Triangulates `dense` and collapses edges (Garland-Heckbert, link condition, no flip) down to
    /// `targetTriangles`; smooth normals recomputed. Colours, UVs and textures are not carried: the low mesh gets
    /// its colour by baking (`TextureBake`).
    public static func decimate(_ dense: PolyMesh, targetTriangles: Int, minQuality: Double = 0.2) -> PolyMesh {
        var tm = TriangleMesh()
        tm.positions = dense.positions.map { SIMD3<Double>($0) }
        tm.triangles = dense.triangulated().triangles
        var options = Decimation.Options(minQuality: minQuality, passes: 8, valence3: true, anchor: 1e-3)
        // two steps: large triangles can go through each other across a thin part; there, the first step's stay
        Decimation.run(&tm, targetTriangles: 5 * targetTriangles, options: options)
        let fine = tm
        options.locked = [Bool](repeating: false, count: fine.positions.count)
        var best: (mesh: TriangleMesh, defects: Int)?
        for attempt in 0..<8 {
            tm = fine
            Decimation.run(&tm, targetTriangles: targetTriangles, options: options)
            let p = tm.positions.map { SIMD3<Float>($0) }
            let bad = MeshRepair.defects(p, tm.triangles)
            // locked zones must stay the exception: past the budget they starve the rest of the object
            if tm.triangles.count <= targetTriangles + targetTriangles / 20, bad.crossing + bad.folded < best?.defects ?? .max {
                best = (tm, bad.crossing + bad.folded)
            }
            if bad.vertices.isEmpty || options.locked.count(where: { $0 }) > targetTriangles / 4 { break }
            // every fine vertex in the box of a faulty triangle, a wider one when that was not enough
            let boxes = tm.triangles.filter { bad.vertices.contains($0.x) && bad.vertices.contains($0.y) && bad.vertices.contains($0.z) }
                .map { t -> (SIMD3<Double>, SIMD3<Double>) in
                    let a = tm.positions[Int(t.x)], b = tm.positions[Int(t.y)], c = tm.positions[Int(t.z)]
                    let lo = simd_min(a, simd_min(b, c)), hi = simd_max(a, simd_max(b, c)), pad = 0.15 * Double(attempt) * simd_length(hi - lo)
                    return (lo - pad, hi + pad)
                }
            let hit = EdgeAwareSmoothing.parallelMap(fine.positions.count) { i in
                let q = fine.positions[i]
                return boxes.contains { l, h in all(q .>= l) && all(q .<= h) }
            }
            for i in hit.indices where hit[i] { options.locked[i] = true }
        }
        if let best { tm = best.mesh }
        var out = PolyMesh()
        out.positions = tm.positions.map { SIMD3<Float>($0) }
        out.faces = tm.triangles.map { SIMD4($0.x, $0.y, $0.z, -1) }
        out.computeNormals()
        out.untangle()
        return out
    }
}
