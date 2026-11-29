// PrintMeshTests.swift - the 3D-print clean-up on synthetic solids: closed, manifold, right genus and volume (tier 0)
// Copyright 2026 Vincent Gourbin

import Foundation
import Testing
import simd
@testable import IdolCore

private func solid(_ n: Int, _ inside: (SIMD3<Double>) -> Bool) -> VoxelSolid {
    var s = VoxelSolid(nx: n, ny: n, nz: n)
    for z in 1..<(n - 1) { for y in 1..<(n - 1) { for x in 1..<(n - 1) where inside(SIMD3(Double(x), Double(y), Double(z))) {
        s[x, y, z] = true
    } } }
    return s
}

private func mesh(_ s: VoxelSolid) -> TriangleMesh {
    var w = s
    w.makeWellComposed()
    let grid = Grid(dims: SIMD3(w.nx, w.ny, w.nz), origin: .zero, cell: 1)
    return TriangleMesh.extract(w, smooth: grid.blur(w.v.map { Float($0) }))
}

@Suite("PrintMesh")
struct PrintMeshTests {
    let c = SIMD3<Double>(repeating: 24)

    @Test func sphereIsClosedGenusZeroWithItsVolume() {
        let r = 15.0
        let m = mesh(solid(48) { simd_length($0 - c) <= r })
        let k = m.check()
        #expect(k.watertight && k.manifold)
        #expect(k.shells == 1 && k.genus == 0)
        let exact = 4.0 / 3.0 * .pi * r * r * r
        #expect(abs(k.volume - exact) / exact < 0.05, "volume \(k.volume) vs \(exact)")
    }

    @Test func torusHasGenusOne() {
        let m = mesh(solid(48) { p in
            let q = p - c
            let ring = (q.x * q.x + q.y * q.y).squareRoot() - 13
            return ring * ring + q.z * q.z <= 25
        })
        let k = m.check()
        #expect(k.watertight && k.manifold && k.shells == 1 && k.genus == 1)
    }

    /// Voxels touching only along an edge or at a corner make a naive surface non-manifold; random noise has
    /// every such configuration. Matter keeps a margin from the grid border, as in `PrintPreparation` (the
    /// repair never writes the border).
    @Test(arguments: [30, 45, 60])
    func ambiguousConfigurationsAndNoiseStayManifold(percent: Int) {
        var edge = VoxelSolid(nx: 10, ny: 10, nz: 10)
        edge[4, 4, 4] = true; edge[5, 5, 4] = true       // edge contact
        edge[4, 4, 6] = true; edge[5, 5, 7] = true       // corner contact
        var cases = [("edge+corner", edge)]
        var rng = SystemRandomNumberGenerator()
        for k in 0..<20 {
            var noise = VoxelSolid(nx: 28, ny: 28, nz: 28)
            for z in 4..<24 { for y in 4..<24 { for x in 4..<24 where Int.random(in: 0..<100, using: &rng) < percent { noise[x, y, z] = true } } }
            cases.append(("noise \(percent)% #\(k)", noise))
        }
        for (name, s) in cases {
            let k = mesh(s).check()
            #expect(k.watertight && k.manifold, "\(name): watertight \(k.watertight) manifold \(k.manifold)")
            #expect(k.volume > 0, "\(name)")   // triangles face outwards
        }
    }

    @Test func decimationKeepsAPrintableShape() {
        var m = mesh(solid(48) { simd_length($0 - c) <= 18 })
        let before = m.check().volume
        let target = m.triangles.count / 5
        Decimation.run(&m, targetTriangles: target)
        let k = m.check()
        #expect(m.triangles.count <= target + 2)
        #expect(k.watertight && k.manifold && k.genus == 0)
        #expect(abs(k.volume - before) / before < 0.02)
    }

    /// Extinction of an opaque shape (κ · cell = 3 inside: a cell absorbs 95 %).
    private func kappa(_ n: Int, _ inside: (SIMD3<Double>) -> Bool) -> (grid: Grid, kappa: [Float]) {
        let grid = Grid(dims: SIMD3(n, n, n), origin: .zero, cell: 1)
        var k = [Float](repeating: 0, count: grid.count)
        for z in 0..<n { for y in 0..<n { for x in 0..<n where inside(SIMD3(Double(x), Double(y), Double(z))) {
            k[grid.index(x, y, z)] = 3
        } } }
        return (grid, k)
    }

    /// A shell open at the bottom (the side the model never sees) comes out solid: only rays from above and the
    /// sides empty space.
    @Test func shellOpenBelowIsSolid() {
        let f = kappa(48) { p in let d = simd_length(p - self.c); return d <= 15 && d >= 13 && p.z > 20 }
        let s = OpacityField.solid(kappa: f.kappa, grid: f.grid)
        #expect(s[24, 24, 24])                       // centre
        #expect(s[24, 24, 22])                       // just above the opening
        #expect(!s[24, 24, 41])                      // above the top
    }

    /// An open-top box (a foosball's pitch, a cup) stays hollow; the gap between two legs stays empty.
    @Test func openTopAndGapsStayEmpty() {
        let box = kappa(40) { p in
            let inBox = p.x >= 8 && p.x <= 32 && p.y >= 8 && p.y <= 32 && p.z >= 8 && p.z <= 24
            let cavity = p.x > 10 && p.x < 30 && p.y > 10 && p.y < 30 && p.z > 10
            return inBox && !cavity
        }
        let s = OpacityField.solid(kappa: box.kappa, grid: box.grid)
        #expect(s[20, 20, 9])                        // the floor
        #expect(!s[20, 20, 18])                      // inside the box: seen from above
        let legs = kappa(32) { p in (p.z < 20 && (abs(p.x - 10) < 2 || abs(p.x - 22) < 2) && abs(p.y - 16) < 2) || (p.z >= 20 && p.z < 24 && p.x > 8 && p.x < 24 && abs(p.y - 16) < 2) }
        #expect(!OpacityField.solid(kappa: legs.kappa, grid: legs.grid)[16, 16, 10])
    }

    @Test func thinPartsGetTheMinimumThickness() {
        var plate = solid(32) { p in p.z == 16 && p.x > 6 && p.x < 26 && p.y > 6 && p.y < 26 }   // one cell thick
        plate.enforceThickness(radius: 1.5)
        let column = (0..<32).filter { plate[16, 16, $0] }.count
        #expect(column >= 3, "plate is \(column) cells thick")
    }

    /// A one-cell nub on a box is a wart: thickened, it became a bead of radius r; shaved, the box is a box.
    /// The plate above (long) is still thickened.
    @Test func shortThinWartsAreShavedNotBeaded() {
        var box = solid(32) { p in abs(p.x - 16) <= 6 && abs(p.y - 16) <= 6 && abs(p.z - 16) <= 6 }
        box[16, 16, 23] = true                                          // nub on the top face
        var beaded = box
        beaded.enforceThickness(radius: 1.5)
        box.enforceThickness(radius: 1.5, shaveBelow: 6)
        #expect(beaded[16, 16, 24], "without shaving the nub grows into a bead")
        #expect(!box[16, 16, 23] && !box[16, 16, 24], "the nub is shaved")
        #expect(box[16, 16, 22], "the box keeps its top")
    }

    /// A short thin neck between two boxes is a bridge: shaving it would cut the object in two.
    @Test func shortThinBridgesAreKept() {
        var s = solid(32) { p in
            let left = p.x >= 4 && p.x <= 13, right = p.x >= 17 && p.x <= 26
            return (left || right) && abs(p.y - 16) <= 4 && abs(p.z - 16) <= 4
                || (p.x > 13 && p.x < 17 && p.y == 16 && p.z == 16)     // neck: 3 cells long, 1 thick
        }
        s.enforceThickness(radius: 1.5, shaveBelow: 6)
        #expect(s[15, 16, 16], "the neck is kept")
        #expect(s.keepLargestComponent() == 0, "still one piece")
    }

    /// A wobbly cup with a handle: `revolve` makes the wall round (every slice's outer radius within half a cell
    /// of its mean) and keeps the handle.
    @Test func revolutionRoundsACupAndKeepsItsHandle() {
        let n = 64, c = 32.0
        func radius(_ x: Double, _ y: Double, _ z: Double) -> Double {
            let a = atan2(y - c, x - c)
            return 18 + 0.9 * sin(3 * a + z / 5)                          // ±0.9 cell, follows the height
        }
        var cup = solid(n) { p in
            let r = ((p.x - c) * (p.x - c) + (p.y - c) * (p.y - c)).squareRoot()
            let wall = r <= radius(p.x, p.y, p.z) && r >= radius(p.x, p.y, p.z) - 4
            let floor = r <= radius(p.x, p.y, p.z) && p.z <= 12
            let handle = p.z >= 24 && p.z <= 44 && abs(p.y - c) <= 1.5 && p.x >= c + 17 && p.x <= c + 26
                && (p.x >= c + 23 || p.z <= 26 || p.z >= 42)
            return p.z >= 8 && p.z <= 50 && (wall || floor || handle)
        }
        let report = cup.revolve()
        #expect(report.roundSlices >= 35, "\(report.roundSlices)/\(report.slices) slices round")
        for z in stride(from: 16, through: 46, by: 6) {
            var reach: [Double] = []
            for k in 0..<72 {
                let a = Double(k) * .pi / 36
                guard abs(sin(a)) > 0.3 || cos(a) < 0 else { continue }     // not towards the handle
                var r = 30.0
                while r > 0, !cup[Int((c + r * cos(a)).rounded()), Int((c + r * sin(a)).rounded()), z] { r -= 0.25 }
                reach.append(r)
            }
            let mean = reach.reduce(0, +) / Double(reach.count)
            #expect(reach.allSatisfy { abs($0 - mean) <= 1.0 }, "z \(z): \(reach.min()!)…\(reach.max()!)")
        }
        #expect(cup[Int(c) + 25, Int(c), 34], "the handle stays")
    }

    /// A square block is not a turned object: `revolve` leaves it alone.
    @Test func revolutionLeavesASquareAlone() {
        let block = solid(48) { p in abs(p.x - 24) <= 12 && abs(p.y - 24) <= 12 && p.z >= 6 && p.z <= 30 }
        var revolved = block
        let report = revolved.revolve()
        #expect(report.roundSlices == 0)
        #expect(revolved.v == block.v)
    }

    @Test func stlHasTheBinaryLayout() throws {
        let m = mesh(solid(24) { simd_length($0 - SIMD3(repeating: 12)) <= 8 })
        let pm = PrintMesh(positions: m.positions.map { SIMD3<Float>($0) },
                           triangles: m.triangles.map { SIMD3<UInt32>(truncatingIfNeeded: $0) },
                           report: PrintReport(triangleCount: m.triangles.count, sizeMM: .zero, volumeCM3: 0, shells: 1,
                                               isWatertight: true, isManifold: true, genus: 0, removedFragments: 0))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("idol-\(UUID()).stl")
        defer { try? FileManager.default.removeItem(at: url) }
        try STLWriter.write(pm, to: url)
        let data = try Data(contentsOf: url)
        #expect(data.count == 84 + 50 * m.triangles.count)
        let count = data.subdata(in: 80..<84).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
        #expect(Int(count) == m.triangles.count)
    }

    // MARK: - Standing on the bed (judged by PrusaSlicer on real objects: Scripts/check-print.sh)

    /// A ball has no flat bottom: `.flat` cuts just deep enough for the contact and the margin, no deeper.
    @Test func flatBaseCutsARoundBottomUntilItStands() {
        var ball = solid(48) { simd_length($0 - c) <= 15 }
        let bottom = ball.zRange!.lowerBound
        var o = PrintOptions(base: .flat)
        o.minContactMM2 = 80; o.stabilityMarginMM = 3
        let stance = PrintPreparation.standUp(&ball, options: o, mmPerCell: 1)
        #expect(stance.hasPrefix("flat cut"), "\(stance)")
        let s = ball.stance(cutAt: ball.zRange!.lowerBound)!
        #expect(s.area >= 80 && s.margin >= 3, "area \(s.area) margin \(s.margin)")
        #expect(ball.zRange!.lowerBound - bottom <= 3, "cut \(ball.zRange!.lowerBound - bottom) cells: deeper than needed")
    }

    /// A heavy slab on one thin leg tips over whatever the cut: `.flat` falls back to a plinth that holds the
    /// centre of mass.
    @Test func flatBaseFallsBackToAPlinthWhenNoCutStands() {
        var t = VoxelSolid(nx: 48, ny: 48, nz: 48)
        for z in 6..<30 { for y in 10..<13 { for x in 10..<13 { t[x, y, z] = true } } }        // leg
        for z in 30..<36 { for y in 10..<34 { for x in 10..<40 { t[x, y, z] = true } } }       // slab, off-centre
        #expect(t.stance(cutAt: 6)!.margin < 0)
        let stance = PrintPreparation.standUp(&t, options: PrintOptions(base: .flat), mmPerCell: 1)
        #expect(stance.hasPrefix("plinth"), "\(stance)")
        let s = t.stance(cutAt: t.zRange!.lowerBound)!
        #expect(s.margin >= 3, "margin \(s.margin) after the plinth")
    }

    /// The footing of a closed box resting on z = 0: its whole bottom on the bed, centre of mass in the middle.
    @Test func footingOfABox() {
        var m = mesh(solid(32) { p in abs(p.x - 16) <= 8 && abs(p.y - 16) <= 5 && p.z >= 4 && p.z <= 20 })
        let zMin = m.positions.map(\.z).min()!
        for i in m.positions.indices where m.positions[i].z < zMin + 1.5 { m.positions[i].z = zMin }
        m.positions = m.positions.map { $0 - SIMD3(0, 0, zMin) }
        let f = Footing(m)
        #expect(f.contact > 100, "contact \(f.contact)")
        #expect(f.margin > 4 && f.margin < 7, "margin \(f.margin)")
    }
}
