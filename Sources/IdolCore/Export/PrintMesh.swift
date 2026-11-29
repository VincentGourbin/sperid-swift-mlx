// PrintMesh.swift - a Gaussian cloud → a closed, solid, single-piece mesh in millimetres for 3D printing (STL)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

public struct PrintOptions: Sendable {
    public enum Base: Sendable, Equatable {
        /// As generated (a rounded bottom may not stand).
        case none
        /// The bottom is cut flat at the lowest height where the object stands: a contact of at least
        /// `minContactMM2` with the centre of mass `stabilityMarginMM` inside it, cutting at least
        /// `flatCutFraction` and at most `maxCutFraction` of the height. When no such cut exists (a ball, a
        /// figure on one thin leg), a plinth holding the centre of mass is added instead.
        case flat
        /// A slab under the object's top-down silhouette (joins legs, adds stability), always wide enough to hold
        /// the centre of mass.
        case plinth
    }
    /// Printed size: the longest side (default, 100 mm — what fits any bed and prints in hours, whatever the
    /// object's proportions) or the height (z, the bed's normal).
    public enum Size: Sendable, Equatable {
        case longestSide(Float)
        case height(Float)
        var mm: Float { switch self { case .longestSide(let v), .height(let v): v } }
    }
    public var size: Size = .longestSide(100)
    /// The printed height. Setting it switches `size` to `.height`; reading it under `.longestSide` gives the
    /// longest side.
    @available(*, deprecated, message: "use size (.height(mm) or .longestSide(mm))")
    public var heightMM: Float {
        get { size.mm }
        set { size = .height(newValue) }
    }
    /// Cells of the clean-up grid along the measure of `size` (192 on 100 mm ≈ 0.5 mm). Every Gaussian is an
    /// exact kernel, widened to 0.6 cell when thinner, so a finer grid sharpens without pitting.
    public var gridCells = 192
    /// Every part ends up at least this thick (wires, sheets, ears); cracks narrower than it close.
    public var minThicknessMM: Float = 1.2
    public var base: Base = .flat
    /// Least and most of the height `.flat` may cut away to find a stable footing.
    public var flatCutFraction: Float = 0.02
    public var maxCutFraction: Float = 0.12
    /// Smallest contact with the bed (mm²) and least distance (mm) from the centre of mass to the contact's
    /// edge for a stance to count as stable (PrusaSlicer warns about bed adhesion under ≈ 80 mm²).
    public var minContactMM2: Float = 80
    public var stabilityMarginMM: Float = 3
    public var plinthThicknessMM: Float = 3
    public var plinthMarginMM: Float = 3
    /// Quadric decimation down to this many triangles (0: none).
    public var maxTriangles = 200_000
    /// Taubin smoothing passes: 60 removes the one-cell voxel steps without shrinking the object
    /// (foosball, 2026-11-16: volume 512.9 → 511.9 cm³, steps gone; 10 left them).
    public var smoothingIterations = 60
    /// Smooths the form before meshing: the solid is blurred by a Gaussian of this σ (mm) and cut again at
    /// half, which flattens the bumps every surface Gaussian leaves (2-3 mm lumps at 100 mm) and rounds
    /// what is thinner than about 2σ; the thickness pass runs after it. 0: off.
    public var formSmoothingMM: Float = 0
    /// Turned object (cup, vase, chess piece): every horizontal slice that is round to within a band (2 cells or
    /// 8 % of its radius, on 70 % of its angles) is made exactly round about one vertical axis; handles, corners
    /// and the rest are left as generated. A prior the generator does not have: off by default.
    public var revolution = false
    /// A part thinner than `minThicknessMM` and shorter than this many times it is a wart, shaved rather than
    /// thickened into a bead; longer ones (wires, rims, sheets) are thickened. 0: thicken everything (0.3.x).
    public var wartShaveFactor: Float = 2
    /// Gaussians below this opacity are ignored. 0: a solid needs every Gaussian — the top of the fox's head is
    /// made of Gaussians below 0.05 opacity, which only add up to an opaque surface along a ray.
    public var minimumOpacity: Float = 0

    /// `heightMM` nil: 100 mm on the longest side; a value keeps the height semantics of 0.3.x.
    public init(heightMM: Float? = nil, minThicknessMM: Float = 1.2, base: Base = .flat, maxTriangles: Int = 200_000) {
        self.size = heightMM.map { .height($0) } ?? .longestSide(100)
        self.minThicknessMM = minThicknessMM
        self.base = base
        self.maxTriangles = maxTriangles
    }
}

/// What a slicer will care about, checked on the final triangles.
public struct PrintReport: Sendable, CustomStringConvertible {
    public var triangleCount: Int
    public var sizeMM: SIMD3<Float>
    public var volumeCM3: Double
    /// Separate closed surfaces (1: one piece).
    public var shells: Int
    /// Every edge has exactly two triangles, in opposite directions: no hole, consistent orientation.
    public var isWatertight: Bool
    /// Watertight and every vertex has a single fan of triangles.
    public var isManifold: Bool
    public var genus: Int
    /// Floating pieces dropped from the generated shape.
    public var removedFragments: Int
    /// Flat faces resting on the bed (z = 0), in mm².
    public var contactMM2: Double = 0
    /// Distance from the centre of mass to the edge of the contact's convex hull, in mm: negative = tips over.
    public var stabilityMarginMM: Double = 0
    /// How the object was given something to stand on (e.g. "flat cut 2.4 mm", "plinth (no stable cut)").
    public var stance = ""
    /// With `PrintOptions.revolution`: how many slices were made round (e.g. "151/190 slices made round").
    public var revolution = ""
    /// Closed (watertight, manifold, one shell) and standing (centre of mass over the contact). Not a slicer's
    /// verdict: overhangs and supports are left to the slicer (see `Scripts/check-print.sh`).
    public var isClosed: Bool { isWatertight && isManifold && shells == 1 && volumeCM3 > 0 }
    public var isStable: Bool { stabilityMarginMM > 0 && contactMM2 > 0 }
    public var isPrintable: Bool { isClosed && isStable }

    public var description: String {
        String(format: "%d triangles, %.1f × %.1f × %.1f mm, %.1f cm³, %d shell(s), genus %d, %@, %@, contact %.0f mm², "
               + "centre of mass %.1f mm inside, %d fragment(s) removed",
               triangleCount, sizeMM.x, sizeMM.y, sizeMM.z, volumeCM3, shells, genus,
               isClosed ? "watertight, manifold" : "NOT closed"
                   + (isWatertight ? "" : " — not watertight") + (isManifold ? "" : " — not manifold"),
               stance, contactMM2, stabilityMarginMM, removedFragments)
            + (revolution.isEmpty ? "" : ", " + revolution)
            + (isPrintable ? "" : isClosed ? " — TIPS OVER" : "")
    }
}

/// A printable mesh: millimetres, z up, standing on z = 0, centred on x = y = 0.
public struct PrintMesh: Sendable {
    public var positions: [SIMD3<Float>]
    public var triangles: [SIMD3<UInt32>]
    public var report: PrintReport
}

public enum PrintPreparation {
    /// Extinction grid → solid (what is not seen from above or the sides; largest piece, minimum thickness, base,
    /// ambiguity-free) →
    /// surface nets → Taubin smoothing → quadric decimation → millimetres, checked.
    public static func prepare(_ cloud: GaussianCloud, options: PrintOptions = .init()) -> PrintMesh? {
        let opt = options
        var clock = Date()
        let timing = ProcessInfo.processInfo.environment["IDOL_PRINT_TIMING"] != nil
        func lap(_ stage: String) {
            if timing { print(String(format: "  print %@ %.2f s", stage, Date().timeIntervalSince(clock))) }
            clock = Date()
        }
        let byHeight: Bool = { if case .height = opt.size { return true } else { return false } }()
        let sizeMM = opt.size.mm
        /// The measure `size` is about: the height, or the longest side.
        func measure(_ extent: SIMD3<Float>) -> Float { byHeight ? extent.z : extent.max() }
        let rMM = opt.minThicknessMM / 2
        // a plinth may be needed even under `.flat` (no stable cut): always leave room for one
        let plinthMM = opt.plinthThicknessMM + max(opt.plinthMarginMM, opt.stabilityMarginMM)
        // first pass: cell from the Gaussians' extent; a second pass corrects it once the floaters are gone
        var cellScale: Float = 1
        var built: (solid: VoxelSolid, grid: Grid, fragments: Int, mmPerCell: Float)?
        for attempt in 0..<2 {
            let targetCells = Float(opt.gridCells)
            let padding = Int(((rMM + plinthMM) / (sizeMM / targetCells)).rounded(.up)) + 4
            guard let g = OpacityField.grid(around: cloud, minimumOpacity: opt.minimumOpacity,
                                            cell: { measure($0) / targetCells * cellScale }, padding: padding) else { return nil }
            let kappa = OpacityField.extinction(cloud, grid: g, minimumOpacity: opt.minimumOpacity)
            lap("extinction \(g.dims)")
            var solid = OpacityField.solid(kappa: kappa, grid: g)
            lap("solid (seen from above and the sides)")
            let fragments = solid.keepLargestComponent()
            guard let b = solid.bounds else { return nil }
            solid.fillCavities()
            lap("pieces + cavities")
            let mmPerCell = sizeMM / measure(SIMD3<Float>(b.hi &- b.lo &+ 1))
            built = (solid, g, fragments, mmPerCell)
            let ratio = mmPerCell / (sizeMM / targetCells)
            if attempt == 0 && (ratio > 1.25 || ratio < 0.8) { cellScale = 1 / ratio } else { break }
        }
        guard var (solid, grid, fragments, mmPerCell) = built else { return nil }
        var revolutionNote = ""
        if opt.revolution {
            let r = solid.revolve()
            fragments += solid.keepLargestComponent()
            solid.fillCavities()
            revolutionNote = "\(r.roundSlices)/\(r.slices) slices made round"
            lap("revolution (\(revolutionNote), \(r.changed) voxels)")
        }
        if opt.formSmoothingMM > 0 {
            solid.smoothForm(sigmaCells: opt.formSmoothingMM / mmPerCell, grid: grid)
            fragments += solid.keepLargestComponent()
            solid.fillCavities()
            lap("form smoothing σ \(opt.formSmoothingMM) mm")
        }
        solid.enforceThickness(radius: rMM / mmPerCell, shaveBelow: opt.wartShaveFactor * opt.minThicknessMM / mmPerCell)
        lap("thickness")
        let stance = standUp(&solid, options: opt, mmPerCell: mmPerCell)
        fragments += solid.keepLargestComponent()
        for _ in 0..<4 {
            solid.fillCavities()
            if solid.makeWellComposed() == 0 { break }
        }
        lap("base (\(stance)) + well-composed")
        let smooth = grid.blur(solid.v.map { Float($0) })
        var mesh = TriangleMesh.extract(solid, smooth: smooth)
        lap("surface (\(mesh.triangles.count) triangles)")
        mesh.taubin(iterations: opt.smoothingIterations)
        lap("smoothing")
        if opt.maxTriangles > 0 { Decimation.run(&mesh, targetTriangles: opt.maxTriangles) }
        lap("decimation")
        // Smoothing rounds the cut: its rim lifts and the bed sees a few mm² (foosball: 3 mm² for 127 in the
        // voxels; the slicer then warns about adhesion). Pull everything within 1.5 cells of the bottom back
        // onto the bed plane.
        if opt.base != .none, let zMin = mesh.positions.map(\.z).min() {
            for i in mesh.positions.indices where mesh.positions[i].z < zMin + 1.5 { mesh.positions[i].z = zMin }
        }
        // cells → millimetres, z up, on the bed, centred
        var lo = SIMD3<Double>(repeating: .greatestFiniteMagnitude), hi = -lo
        for p in mesh.positions { lo = simd_min(lo, p); hi = simd_max(hi, p) }
        guard lo.z < hi.z else { return nil }
        let scale = Double(sizeMM) / Double(measure(SIMD3<Float>(hi - lo)))
        let centre = SIMD3((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)
        mesh.positions = mesh.positions.map { ($0 - centre) * scale }
        let check = mesh.check()
        let footing = Footing(mesh)
        let size = SIMD3<Float>((hi - lo) * scale)
        let report = PrintReport(triangleCount: mesh.triangles.count, sizeMM: size, volumeCM3: check.volume / 1000,
                                 shells: check.shells, isWatertight: check.watertight, isManifold: check.manifold,
                                 genus: check.genus, removedFragments: fragments, contactMM2: footing.contact,
                                 stabilityMarginMM: footing.margin, stance: stance, revolution: revolutionNote)
        return PrintMesh(positions: mesh.positions.map { SIMD3<Float>($0) },
                         triangles: mesh.triangles.map { SIMD3<UInt32>(truncatingIfNeeded: $0) }, report: report)
    }

    /// Gives the solid something to stand on (`options.base`); returns what was done, for the report.
    static func standUp(_ solid: inout VoxelSolid, options opt: PrintOptions, mmPerCell: Float) -> String {
        guard let zr = solid.zRange else { return "empty" }
        let margin = opt.stabilityMarginMM / mmPerCell
        let minArea = Int((opt.minContactMM2 / (mmPerCell * mmPerCell)).rounded(.up))
        func plinth(_ why: String) -> String {
            let com = solid.centreOfMass(above: zr.lowerBound)
            solid.addPlinth(thickness: max(1, Int((opt.plinthThicknessMM / mmPerCell).rounded())),
                            margin: max(opt.plinthMarginMM, opt.stabilityMarginMM) / mmPerCell, holding: com)
            return why.isEmpty ? "plinth" : "plinth (\(why))"
        }
        switch opt.base {
        case .none:
            return "as generated"
        case .plinth:
            return plinth("")
        case .flat:
            // the lowest cut, between flatCutFraction and maxCutFraction of the height, on which the object
            // stands: enough contact, centre of mass well inside it
            let first = zr.lowerBound + max(1, Int((Float(zr.count) * opt.flatCutFraction).rounded()))
            let last = max(first, zr.lowerBound + Int((Float(zr.count) * opt.maxCutFraction).rounded()))
            var best: (z: Int, margin: Float)?
            for z in first...min(last, zr.upperBound) {
                guard let s = solid.stance(cutAt: z) else { continue }
                if s.area >= minArea && s.margin >= margin {
                    solid.cut(below: z)
                    return String(format: "flat cut %.1f mm", Float(z - zr.lowerBound) * mmPerCell)
                }
                if s.margin > (best?.margin ?? -.infinity) { best = (z, s.margin) }
            }
            // no stable cut: keep the shallowest one (the object's own bottom) and hold it with a plinth
            solid.cut(below: first)
            let why = best.map { String(format: "no stable cut within %.0f%% of the height, best margin %.1f mm",
                                         opt.maxCutFraction * 100, $0.margin * mmPerCell) } ?? "no stable cut"
            return plinth(why)
        }
    }
}

/// How a closed mesh (millimetres, standing on z = 0) rests on the bed: the flat faces on it, and the distance
/// from its centre of mass to the edge of their convex hull (negative: it tips over).
struct Footing {
    var contact = 0.0
    var margin = -Double.infinity

    init(_ mesh: TriangleMesh) {
        var volume = 0.0, moment = SIMD3<Double>.zero
        var points: [SIMD2<Int>] = []
        let q = 100.0   // hull on a 0.01 mm lattice
        for t in mesh.triangles {
            let a = mesh.positions[Int(t.x)], b = mesh.positions[Int(t.y)], c = mesh.positions[Int(t.z)]
            let v = simd_dot(a, simd_cross(b, c)) / 6
            volume += v
            moment += v * (a + b + c) / 4
            if max(a.z, b.z, c.z) < 0.05 {
                let n = simd_cross(b - a, c - a)
                if n.z < 0 {
                    contact += simd_length(n) / 2
                    for p in [a, b, c] { points.append(SIMD2(Int((p.x * q).rounded()), Int((p.y * q).rounded()))) }
                }
            }
        }
        guard volume > 0 else { return }
        let com = moment / volume
        let hull = VoxelSolid.convexHull(points)
        margin = Double(VoxelSolid.signedMargin(SIMD2(Float(com.x * q), Float(com.y * q)), hull)) / q
    }
}

/// Binary STL (millimetres, the unit every slicer assumes).
public enum STLWriter {
    public static func write(_ mesh: PrintMesh, to url: URL) throws {
        var data = Data(count: 80)
        data.replaceSubrange(0..<min(80, 40), with: Array("sperid-swift-mlx Idol, millimetres, z up".utf8.prefix(40)))
        var n = UInt32(mesh.triangles.count).littleEndian
        withUnsafeBytes(of: &n) { data.append(contentsOf: $0) }
        data.reserveCapacity(84 + 50 * mesh.triangles.count)
        var record = [Float](repeating: 0, count: 12)
        for t in mesh.triangles {
            let a = mesh.positions[Int(t.x)], b = mesh.positions[Int(t.y)], c = mesh.positions[Int(t.z)]
            let nrm = simd_normalize(simd_cross(b - a, c - a))
            let normal = nrm.x.isFinite ? nrm : SIMD3<Float>(0, 0, 1)
            for (k, v) in [normal, a, b, c].enumerated() { record[3 * k] = v.x; record[3 * k + 1] = v.y; record[3 * k + 2] = v.z }
            record.withUnsafeBytes { data.append(contentsOf: $0) }
            data.append(contentsOf: [0, 0])
        }
        try data.write(to: url, options: .atomic)
    }
}
