// SplatRayColor.swift - the colour a 3DGS renderer shows along one ray: front-to-back over the Gaussians it crosses
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// Gaussians in the export frame (y-up, `SplatMesh.yUp`) on a uniform grid of cells, each listed in every cell
/// its 3σ box touches. Along a ray every Gaussian contributes α = opacity · exp(−½ q*), q* its smallest
/// Mahalanobis distance to the ray (ray-traced 3DGS), at the depth of that minimum; colour = 0.5 + C0 · f_dc.
public struct SplatRayColor: Sendable {
    struct G { var mu: SIMD3<Float>; var inv: simd_float3x3; var opacity: Float; var color: SIMD3<Float> }
    let gaussians: [G]
    let cellStart: [Int32]       // CSR over cells
    let cellItems: [Int32]
    let origin: SIMD3<Float>, cell: Float, dims: SIMD3<Int32>

    public init(_ cloud: GaussianCloud, minimumOpacity: Float = 0.004, cells: Int = 128) {
        var gs: [G] = [], boxes: [(SIMD3<Float>, SIMD3<Float>)] = []
        var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
        for i in 0..<cloud.count where cloud.opacity[i] >= minimumOpacity {
            let mu = SplatMesh.yUp(SIMD3(cloud.xyz[3 * i], cloud.xyz[3 * i + 1], cloud.xyz[3 * i + 2]))
            let q = simd_quatf(ix: cloud.rotation[4 * i + 1], iy: cloud.rotation[4 * i + 2], iz: cloud.rotation[4 * i + 3], r: cloud.rotation[4 * i])
            let s = simd_max(SIMD3(cloud.scaling[3 * i], cloud.scaling[3 * i + 1], cloud.scaling[3 * i + 2]), SIMD3(repeating: 1e-6))
            // object frame → export frame: (x, y, z) → (x, z, −y)
            let toY = simd_float3x3(rows: [SIMD3(1, 0, 0), SIMD3(0, 0, 1), SIMD3(0, -1, 0)])
            let r = toY * simd_float3x3(q)
            let inv = r * simd_float3x3(diagonal: 1 / (s * s)) * r.transpose
            let ext = SIMD3<Float>((0..<3).map { k in 3 * (0..<3).map { j in r[j][k] * r[j][k] * s[j] * s[j] }.reduce(0, +).squareRoot() })
            let c = simd_clamp(0.5 + MeshExtraction.shC0 * SIMD3(cloud.featuresDC[3 * i], cloud.featuresDC[3 * i + 1], cloud.featuresDC[3 * i + 2]),
                               .zero, SIMD3(repeating: 1))
            gs.append(G(mu: mu, inv: inv, opacity: cloud.opacity[i], color: c))
            boxes.append((mu - ext, mu + ext))
            lo = simd_min(lo, mu); hi = simd_max(hi, mu)
        }
        gaussians = gs
        let size = max((hi - lo).max(), 1e-6)
        let cl = size / Float(cells), og = lo - 2 * cl, d = SIMD3<Int32>(((hi - lo) / cl).rounded(.up)) &+ 5
        cell = cl; origin = og; dims = d
        let nCells = Int(d.x) * Int(d.y) * Int(d.z)
        func range(_ b: (SIMD3<Float>, SIMD3<Float>)) -> (SIMD3<Int32>, SIMD3<Int32>) {
            (simd_clamp(SIMD3<Int32>(((b.0 - og) / cl).rounded(.down)), .zero, d &- 1),
             simd_clamp(SIMD3<Int32>(((b.1 - og) / cl).rounded(.down)), .zero, d &- 1))
        }
        var counts = [Int32](repeating: 0, count: nCells + 1)
        func idx(_ x: Int32, _ y: Int32, _ z: Int32) -> Int { (Int(z) * Int(d.y) + Int(y)) * Int(d.x) + Int(x) }
        for b in boxes {
            let (a, c) = range(b)
            for z in a.z...c.z { for y in a.y...c.y { for x in a.x...c.x { counts[idx(x, y, z) + 1] += 1 } } }
        }
        for i in 0..<nCells { counts[i + 1] += counts[i] }
        var fill = counts, items = [Int32](repeating: 0, count: Int(counts[nCells]))
        for (g, b) in boxes.enumerated() {
            let (a, c) = range(b)
            for z in a.z...c.z { for y in a.y...c.y { for x in a.x...c.x {
                let k = idx(x, y, z); items[Int(fill[k])] = Int32(g); fill[k] += 1
            } } }
        }
        cellStart = counts
        cellItems = items
    }

    /// Composited colour along `origin + t·dir` (`dir` unit), 0 ≤ t ≤ `length`, and the opacity reached.
    /// Per-thread scratch: a visit stamp per Gaussian and the hit list, reused across rays.
    public final class Scratch {
        var stamp: [UInt32]; var tag: UInt32 = 0
        var hits: [(t: Float, a: Float, c: SIMD3<Float>)] = []
        public init(_ s: SplatRayColor) { stamp = [UInt32](repeating: 0, count: s.gaussians.count); hits.reserveCapacity(256) }
    }

    public func color(from o: SIMD3<Float>, direction dir: SIMD3<Float>, length: Float, scratch: Scratch? = nil) -> (SIMD3<Float>, Float) {
        let s = sample(from: o, direction: dir, length: length, scratch: scratch)
        return (s.color, s.alpha)
    }

    /// `color`, plus the largest single opacity met (`peak`): below ~0.3 the ray only crossed haze — faint
    /// Gaussians the model invented for what the image did not show — and one ray is a noisy estimate.
    public func sample(from o: SIMD3<Float>, direction dir: SIMD3<Float>, length: Float, scratch: Scratch? = nil)
        -> (color: SIMD3<Float>, alpha: Float, peak: Float) {
        // cells along the segment (sampled at half a cell), Gaussians deduplicated
        let sc = scratch ?? Scratch(self)
        sc.tag &+= 1
        if sc.tag == 0 { sc.stamp = [UInt32](repeating: 0, count: gaussians.count); sc.tag = 1 }
        sc.hits.removeAll(keepingCapacity: true)
        // only the part of the segment inside the grid (rays that start far outside cross empty space)
        let boxLo = origin, boxHi = origin + SIMD3<Float>(dims) * cell
        var t0: Float = 0, t1 = length
        for k in 0..<3 {
            if abs(dir[k]) < 1e-12 { if o[k] < boxLo[k] || o[k] > boxHi[k] { t1 = -1 }; continue }
            let a = (boxLo[k] - o[k]) / dir[k], b = (boxHi[k] - o[k]) / dir[k]
            t0 = max(t0, min(a, b)); t1 = min(t1, max(a, b))
        }
        let steps = t1 > t0 ? Int(((t1 - t0) / (0.5 * cell)).rounded(.up)) : -1
        // cells come in ray order: once the light collected so far is spent, a few more cells (Gaussians that
        // reach back a little) and stop — what lies deeper cannot show
        var remaining: Float = 1, tail = -1
        for s in stride(from: 0, through: steps, by: 1) {
            if tail == 0 { break }
            if tail > 0 { tail -= 1 } else if remaining < 1e-3 { tail = 6 }
            let p = o + dir * (t0 + Float(s) * 0.5 * cell)
            let c = SIMD3<Int32>(((p - origin) / cell).rounded(.down))
            guard all(c .>= 0) && all(c .< dims) else { continue }
            let k = (Int(c.z) * Int(dims.y) + Int(c.y)) * Int(dims.x) + Int(c.x)
            for j in cellStart[k]..<cellStart[k + 1] {
                let gi = cellItems[Int(j)]
                guard sc.stamp[Int(gi)] != sc.tag else { continue }
                sc.stamp[Int(gi)] = sc.tag
                let g = gaussians[Int(gi)]
                let m = o - g.mu, sd = g.inv * dir, dd = simd_dot(dir, sd)
                guard dd > 0 else { continue }
                let t = -simd_dot(m, sd) / dd
                guard t >= 0 && t <= length else { continue }
                let q = simd_dot(m, g.inv * m) - simd_dot(m, sd) * simd_dot(m, sd) / dd
                let a = min(0.99, g.opacity * exp(-0.5 * max(q, 0)))
                if a > 1.0 / 255 { sc.hits.append((t, a, g.color)); remaining *= 1 - a }
            }
        }
        sc.hits.sort { $0.t < $1.t }
        var color = SIMD3<Float>.zero, transmittance: Float = 1, peak: Float = 0
        for h in sc.hits {
            peak = max(peak, h.a)
            color += transmittance * h.a * h.c
            transmittance *= 1 - h.a
            if transmittance < 1e-3 { break }
        }
        let alpha = 1 - transmittance
        return (alpha > 1e-4 ? color / alpha : SIMD3(repeating: 0.5), alpha, peak)
    }

    /// The colour a viewer outside sees at surface point `p` (outward unit normal `n`): the column from `out`
    /// along +n (the next surface, or far out) through every faint shell to `inside` below `p`, composited front
    /// to back. (Averaging extra rays offset in the tangent plane where only haze is crossed was measured on the
    /// owl: no visible change for 3.6× the time — not kept.)
    public func seen(at p: SIMD3<Float>, normal n: SIMD3<Float>, out: Float, inside: Float, scratch: Scratch) -> (color: SIMD3<Float>, alpha: Float) {
        let s = sample(from: p + n * out, direction: -n, length: out + inside, scratch: scratch)
        return (s.color, s.alpha)
    }
}
