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
        Decimation.run(&tm, targetTriangles: targetTriangles, options: .init(minQuality: minQuality, passes: 8, valence3: true, anchor: 1e-3))
        var out = PolyMesh()
        out.positions = tm.positions.map { SIMD3<Float>($0) }
        out.faces = tm.triangles.map { SIMD4($0.x, $0.y, $0.z, -1) }
        out.computeNormals()
        return out
    }
}
