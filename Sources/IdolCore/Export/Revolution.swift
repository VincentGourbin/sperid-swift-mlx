// Revolution.swift - opt-in prior for turned objects (cups, vases, chess pieces): round slices made exactly round
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// The generator does not know that a cup is turned: its walls come out 0.1-0.25 mm out of round at 100 mm and its
/// rim 1 mm uneven, deviations that follow the object, not the grid (2026-11-21). This prior puts the
/// symmetry back, slice by slice, around one vertical axis; what is not round (a square base, handles, a head) is
/// left as generated.
extension VoxelSolid {
    struct RevolutionReport { var roundSlices = 0; var slices = 0; var changed = 0 }

    /// For each horizontal slice, around the axis: a ring (1 cell wide) is matter in the revolved profile when at
    /// least half of it is. The slice is round when at least `agreement` of its 64 angular wedges match that
    /// profile except within `band` of its edges (handles, feet, corners disagree); then, in the wedges that
    /// match, every voxel within the band takes the profile's value: dents filled, bumps shaved, the rim level.
    /// `band`: max(`bandCells`, `bandFraction` × the slice's outer radius). A slice is round only if the outer radius
    /// of its matching wedges spreads by at most `maxSpread` (standard deviation over mean, + half a cell).
    @discardableResult
    mutating func revolve(bandCells: Float = 2, bandFraction: Float = 0.08, agreement: Float = 0.7,
                          maxSpread: Float = 0.03) -> RevolutionReport {
        guard let b = bounds else { return RevolutionReport() }
        let wedges = 64
        // axis x = a + b·z, y = c + d·z, refined on the round slices (handles excluded by the band)
        var axis = (a: 0.0, b: 0.0, c: 0.0, d: 0.0)
        do {
            var s = SIMD2<Double>.zero, n = 0.0
            for z in b.lo.z...b.hi.z { for y in b.lo.y...b.hi.y { for x in b.lo.x...b.hi.x where self[x, y, z] {
                s += SIMD2(Double(x), Double(y)); n += 1
            } } }
            axis.a = s.x / n; axis.c = s.y / n
        }
        struct Slice { var revolved: [Bool]; var band: Double; var good: [Bool]; var round: Bool; var core: SIMD2<Double>; var coreCount: Double }
        func analyse(_ z: Int) -> Slice? {
            let cx = axis.a + axis.b * Double(z), cy = axis.c + axis.d * Double(z)
            let maxR = Int((Double(max(nx, ny)) * 1.5).rounded(.up))
            var total = [Int](repeating: 0, count: maxR + 2), filled = total
            var any = false
            for y in 0..<ny { for x in 0..<nx {
                let r = Int(((Double(x) - cx) * (Double(x) - cx) + (Double(y) - cy) * (Double(y) - cy)).squareRoot())
                total[r] += 1
                if self[x, y, z] { filled[r] += 1; any = true }
            } }
            guard any else { return nil }
            let revolved = (0..<total.count).map { total[$0] > 0 && 2 * filled[$0] >= total[$0] }
            var edges: [Double] = []
            for k in 1..<revolved.count where revolved[k] != revolved[k - 1] { edges.append(Double(k)) }
            guard let outer = edges.last else { return nil }
            let band = max(Double(bandCells), Double(bandFraction) * outer)
            var bad = [Int](repeating: 0, count: wedges)
            var core = SIMD2<Double>.zero, coreCount = 0.0
            for y in 0..<ny { for x in 0..<nx {
                let dx = Double(x) - cx, dy = Double(y) - cy
                let r = (dx * dx + dy * dy).squareRoot()
                let m = self[x, y, z]
                if m && r <= outer + band { core += SIMD2(Double(x), Double(y)); coreCount += 1 }
                guard m != revolved[Int(r)] else { continue }
                let dist = edges.map { abs(r - $0) }.min()!
                if dist > band {
                    let w = Int((atan2(dy, dx) + .pi) / (2 * .pi) * Double(wedges)) % wedges
                    bad[w] += 1
                }
            } }
            let good = bad.map { $0 < 2 }
            let round = Float(good.filter { $0 }.count) >= agreement * Float(wedges)
            return Slice(revolved: revolved, band: band, good: good, round: round, core: core, coreCount: coreCount)
        }
        for _ in 0..<3 {
            // least squares on the round slices' core centroids, weighted by their size
            var sw = 0.0, sz = 0.0, szz = 0.0, sx = 0.0, sxz = 0.0, sy = 0.0, syz = 0.0
            for z in b.lo.z...b.hi.z {
                guard let s = analyse(z), s.round, s.coreCount > 0 else { continue }
                let w = s.coreCount, c = s.core / s.coreCount, zd = Double(z)
                sw += w; sz += w * zd; szz += w * zd * zd; sx += w * c.x; sxz += w * c.x * zd; sy += w * c.y; syz += w * c.y * zd
            }
            guard sw > 0 else { break }
            let det = sw * szz - sz * sz
            if abs(det) < 1e-9 * sw * sw {
                axis = (sx / sw, 0, sy / sw, 0)
            } else {
                axis = ((sx * szz - sz * sxz) / det, (sw * sxz - sz * sx) / det, (sy * szz - sz * syz) / det, (sw * syz - sz * sy) / det)
            }
        }
        // The profile, continuous: the filled share of every ring, smoothed along the radius ([1 2 1]) and the
        // height ([1 4 6 4 1]), read at each voxel's exact radius — slice by slice, whole rings jumped by a cell
        // from one slice to the next and left terraces.
        let maxR = Int((Double(max(nx, ny)) * 1.5).rounded(.up)) + 2
        let zs = Array(b.lo.z...b.hi.z)
        var cov = [[Double]](repeating: [Double](repeating: 0, count: maxR), count: zs.count)
        for (j, z) in zs.enumerated() {
            let cx = axis.a + axis.b * Double(z), cy = axis.c + axis.d * Double(z)
            var total = [Double](repeating: 0, count: maxR)
            for y in 0..<ny { for x in 0..<nx {
                let r = Int(((Double(x) - cx) * (Double(x) - cx) + (Double(y) - cy) * (Double(y) - cy)).squareRoot())
                total[r] += 1
                if self[x, y, z] { cov[j][r] += 1 }
            } }
            for k in 0..<maxR { cov[j][k] = total[k] > 0 ? cov[j][k] / total[k] : 0 }
        }
        var smooth = cov
        for j in zs.indices { for k in 0..<maxR {
            var acc = 0.0, w = 0.0
            for (dz, wz) in [(-2, 1.0), (-1, 4), (0, 6), (1, 4), (2, 1)] where zs.indices.contains(j + dz) {
                for (dk, wk) in [(-1, 1.0), (0, 2), (1, 1)] where k + dk >= 0 && k + dk < maxR {
                    acc += wz * wk * cov[j + dz][k + dk]; w += wz * wk
                }
            }
            smooth[j][k] = acc / w
        } }
        var report = RevolutionReport()
        // the last round slice's edges, for the slices just above it whose profile has none (a rim's crest, uneven
        // by a millimetre: what stands above its mean height is shaved)
        var below: (edges: [Double], z: Int)?
        for (j, z) in zs.enumerated() {
            let f = smooth[j]
            func at(_ r: Double) -> Double {            // ring k is centred on k + 0.5
                let t = max(0, r - 0.5), k = min(Int(t), maxR - 2), u = t - Double(k)
                return f[k] * (1 - u) + f[k + 1] * u
            }
            var edges: [Double] = []
            for k in 0..<(maxR - 1) where (f[k] - 0.5) * (f[k + 1] - 0.5) < 0 {
                edges.append(Double(k) + 0.5 + (0.5 - f[k]) / (f[k + 1] - f[k]))
            }
            let inherited = edges.isEmpty
            if inherited {
                guard let b = below, z - b.z <= 3, f.contains(where: { $0 > 0 }) else { continue }
                edges = b.edges
            }
            let outer = edges.last!
            report.slices += 1
            let band = max(Double(bandCells), Double(bandFraction) * outer)
            let cx = axis.a + axis.b * Double(z), cy = axis.c + axis.d * Double(z)
            var bad = [Int](repeating: 0, count: wedges)
            var reach = [Double](repeating: 0, count: wedges)   // outer radius of the matter, per wedge
            var fixes: [(i: Int, want: Bool, wedge: Int, r: Double)] = []
            for y in 0..<ny { for x in 0..<nx {
                let dx = Double(x) - cx, dy = Double(y) - cy
                let r = (dx * dx + dy * dy).squareRoot()
                let w = Int((atan2(dy, dx) + .pi) / (2 * .pi) * Double(wedges)) % wedges
                let has = self[x, y, z]
                if has && r <= outer + band { reach[w] = max(reach[w], r) }
                let want = inherited ? false : at(r) >= 0.5
                guard has != want else { continue }
                if edges.map({ abs(r - $0) }).min()! > band { bad[w] += 1 } else { fixes.append((index(x, y, z), want, w, r)) }
            } }
            let good = bad.map { $0 < 2 }
            guard Float(good.filter { $0 }.count) >= agreement * Float(wedges) else { continue }
            if !inherited {
                // round, not just close: a square's sides sit within the band of its mean circle too
                let rs = (0..<wedges).filter { good[$0] && reach[$0] > 0 }.map { reach[$0] }
                let mean = rs.reduce(0, +) / Double(max(rs.count, 1))
                let sd = (rs.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(max(rs.count, 1))).squareRoot()
                guard mean > 0, sd <= Double(maxSpread) * mean + 0.5 else { continue }
                below = (edges, z)
            }
            report.roundSlices += 1
            // inside the outer wall every fix applies; on and outside it only in the wedges that match (a handle's
            // root is neither a dent nor a bump)
            for fix in fixes where good[fix.wedge] || fix.r < outer - band {
                v[fix.i] = fix.want ? 1 : 0
                report.changed += 1
            }
        }
        return report
    }
}
