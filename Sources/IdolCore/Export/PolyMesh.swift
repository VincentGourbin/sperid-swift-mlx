// PolyMesh.swift - the export mesh: welded positions, triangles or quads, UVs per face corner, optional textures
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// Welded positions shared by every face (seams never duplicate a position: decimation, quad remeshing and
/// rigging need one vertex per surface point). UVs have their own vertices, indexed per face corner, so a UV seam
/// is two UV vertices on one position. Faces are triangles (`w == -1`) or quads, counter-clockwise from outside.
/// Frame and unit are the writer's business (`SplatMesh` convention: y-up, metres).
public struct PolyMesh: Sendable {
    public var positions: [SIMD3<Float>] = []
    public var faces: [SIMD4<Int32>] = []
    /// Per position (smooth shading); empty → computed by `computeNormals()`.
    public var normals: [SIMD3<Float>] = []
    /// Per position, linear 0…1; empty when the colour lives in `baseColor`.
    public var colors: [SIMD3<Float>] = []
    public var uvs: [SIMD2<Float>] = []
    /// Parallel to `faces` (same corner order); empty when there are no UVs.
    public var faceUVs: [SIMD4<Int32>] = []
    /// Per UV vertex: tangent (xyz, along +u) and handedness (w, bitangent = w · normal × tangent, along +v).
    public var tangents: [SIMD4<Float>] = []
    /// Base colour texture (sRGB) and tangent-space normal map (OpenGL convention: green = +v).
    public var baseColor: RGBAImage?
    public var normalMap: RGBAImage?

    public init() {}

    public var quadCount: Int { faces.reduce(0) { $0 + ($1.w >= 0 ? 1 : 0) } }
    public var triangleCount: Int { faces.reduce(0) { $0 + ($1.w >= 0 ? 2 : 1) } }

    @inline(__always) public static func corners(_ f: SIMD4<Int32>) -> Int { f.w >= 0 ? 4 : 3 }

    /// Triangles (quads split 0-1-2, 0-2-3) and, for each, the face it came from.
    public func triangulated() -> (triangles: [SIMD3<Int32>], face: [Int32]) {
        var t = [SIMD3<Int32>](), f = [Int32]()
        t.reserveCapacity(triangleCount); f.reserveCapacity(triangleCount)
        for (i, q) in faces.enumerated() {
            t.append(SIMD3(q.x, q.y, q.z)); f.append(Int32(i))
            if q.w >= 0 { t.append(SIMD3(q.x, q.z, q.w)); f.append(Int32(i)) }
        }
        return (t, f)
    }

    /// Area-weighted smooth normals per position.
    public mutating func computeNormals() {
        var n = [SIMD3<Float>](repeating: .zero, count: positions.count)
        for q in faces {
            let p0 = positions[Int(q.x)], p1 = positions[Int(q.y)], p2 = positions[Int(q.z)]
            let fn = q.w >= 0 ? simd_cross(p2 - p0, positions[Int(q.w)] - p1) : simd_cross(p1 - p0, p2 - p0)
            for k in 0..<Self.corners(q) { n[Int(q[k])] += fn }
        }
        normals = n.map { let l = simd_length($0); return l > 0 ? $0 / l : SIMD3(0, 1, 0) }
    }

    public var bounds: (lo: SIMD3<Float>, hi: SIMD3<Float>) {
        var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
        for p in positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        return (lo, hi)
    }

    /// Tangents per UV vertex from the UV gradients (accumulated over the faces, orthogonalised against the
    /// position's normal): what the normal map is baked against, and what the GLB carries.
    public mutating func computeTangents() {
        if normals.count != positions.count { computeNormals() }
        var t = [SIMD3<Float>](repeating: .zero, count: uvs.count), b = t
        var owner = [Int32](repeating: -1, count: uvs.count)
        for (f, q) in faces.enumerated() {
            let u = faceUVs[f]
            for (i, j, k) in (q.w >= 0 ? [(0, 1, 2), (0, 2, 3)] : [(0, 1, 2)]) {
                let e1 = positions[Int(q[j])] - positions[Int(q[i])], e2 = positions[Int(q[k])] - positions[Int(q[i])]
                let d1 = uvs[Int(u[j])] - uvs[Int(u[i])], d2 = uvs[Int(u[k])] - uvs[Int(u[i])]
                let det = d1.x * d2.y - d2.x * d1.y
                guard abs(det) > 1e-20 else { continue }
                let tt = (e1 * d2.y - e2 * d1.y) / det, bb = (e2 * d1.x - e1 * d2.x) / det
                for c in [i, j, k] { t[Int(u[c])] += tt; b[Int(u[c])] += bb; owner[Int(u[c])] = q[c] }
            }
        }
        tangents = uvs.indices.map { i in
            let n = owner[i] >= 0 ? normals[Int(owner[i])] : SIMD3<Float>(0, 1, 0)
            var x = t[i] - n * simd_dot(n, t[i])
            if simd_length(x) < 1e-12 { x = simd_normalize(abs(n.x) < 0.9 ? simd_cross(n, SIMD3(1, 0, 0)) : simd_cross(n, SIMD3(0, 1, 0))) }
            x = simd_normalize(x)
            return SIMD4(x, simd_dot(simd_cross(n, x), b[i]) < 0 ? -1 : 1)
        }
    }

    public func bvh() -> MeshBVH { MeshBVH(positions: positions, triangles: triangulated().triangles) }
}

extension PolyMesh {
    /// The extracted splat surface (quads, vertex colours) as a `PolyMesh` — same positions, same order.
    public init(_ mesh: SplatMesh) {
        positions = mesh.positions
        normals = mesh.normals
        colors = mesh.colors
        faces = mesh.quads.map { SIMD4<Int32>(truncatingIfNeeded: $0) }
    }
}

extension PolyMesh {
    /// A printable mesh (millimetres, z up) as a `PolyMesh`.
    public init(_ mesh: PrintMesh) {
        positions = mesh.positions
        faces = mesh.triangles.map { SIMD4<Int32>(Int32($0.x), Int32($0.y), Int32($0.z), -1) }
    }
}
