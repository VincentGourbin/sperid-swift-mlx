// SplatMesh.swift - a coloured triangle mesh extracted from a Gaussian cloud (density grid + surface nets)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

/// A quad mesh in the export frame (**y-up**, metres: the object spans about 1 m), with per-vertex normals
/// and sRGB colours. Quads are split into two triangles by the writers.
public struct SplatMesh: Sendable {
    public var positions: [SIMD3<Float>] = []
    public var normals: [SIMD3<Float>] = []
    public var colors: [SIMD3<Float>] = []         // sRGB, 0…1
    public var quads: [SIMD4<UInt32>] = []

    public var triangleCount: Int { 2 * quads.count }

    /// Object frame (z-up, `GaussianCloud`) → export frame (y-up): (x, y, z) → (x, z, −y).
    static func yUp(_ p: SIMD3<Float>) -> SIMD3<Float> { SIMD3(p.x, p.z, -p.y) }
}

public struct MeshExtractionOptions: Sendable {
    /// Grid cells along the object's longest side.
    public var resolution = 192
    /// Unused since 0.4: the surface is where a ray loses half its light (`OpacityField`), not an iso-level of a
    /// blurred density — that one sat in the Gaussians' tails and made every object puffy.
    @available(*, deprecated, message: "the surface is the transmittance-0.5 surface; this value is ignored")
    public var isoFraction: Float {
        get { 0 }
        set { }
    }
    /// Gaussians below this opacity are ignored. 0: thin parts (the top of the fox's head) are made of Gaussians
    /// below 0.05 that only add up to an opaque surface along a ray.
    public var minimumOpacity: Float = 0
    /// Taubin passes that remove the one-cell voxel steps.
    public var smoothingIterations = 60
    /// Extra Taubin passes weighted by how unsure the model is: full where the nearby Gaussians are all faint
    /// (the invented back of an object: a thick haze of 0.02-0.08 opacity whose half-transmittance surface is
    /// noise), none where an opaque Gaussian is near (what the input image showed). 0: off.
    /// The filter keeps what is wider than ~20 cells: the grain of the haze is 6-10 cells wide, and the plain Taubin
    /// pass band (9 cells) let it through.
    public var confidenceSmoothing = 800
    static let hazeMu = -0.505
    /// Vertex colours as a viewer outside sees them (`SplatRayColor.seen`), not a κ-weighted mean of the
    /// neighbourhood — which, under a haze, reaches the dark Gaussians of the core. Off: the mean (before Jalon 8).
    public var colorFromOutside = true
    /// Passes that take the bumps out without rounding the edges, where the model is sure (0: off).
    public var edgeAwareSmoothing = 20
    /// Pieces smaller than this fraction of the largest are dropped (floaters).
    public var minimumPieceFraction = 0.01

    public init(resolution: Int = 192, minimumOpacity: Float = 0, smoothingIterations: Int = 60) {
        self.resolution = resolution
        self.minimumOpacity = minimumOpacity
        self.smoothingIterations = smoothingIterations
    }

    @available(*, deprecated, message: "isoFraction is ignored since 0.4")
    public init(resolution: Int = 192, isoFraction: Float, minimumOpacity: Float = 0) {
        self.init(resolution: resolution, minimumOpacity: minimumOpacity)
    }
}

public enum MeshExtraction {
    static let shC0: Float = 0.28209479177387814

    /// Every Gaussian as an exact extinction kernel; the surface a renderer shows (transmittance 0.5, seen from
    /// above and from the sides), floaters dropped; surface nets, Taubin smoothing; colours from the
    /// Gaussians that make the surface; y-up, about 1 m.
    public static func extract(_ cloud: GaussianCloud, options: MeshExtractionOptions = .init()) -> SplatMesh {
        let n = max(16, options.resolution)
        guard let grid = OpacityField.grid(around: cloud, minimumOpacity: options.minimumOpacity,
                                           cell: { $0.max() / Float(n - 8) }, padding: 4 + (options.confidenceSmoothing > 0 ? HazeField.margin : 0)) else { return SplatMesh() }
        let field = OpacityField.extinction(cloud, grid: grid, minimumOpacity: options.minimumOpacity, withColor: true)
        let kappa = options.confidenceSmoothing > 0
            ? HazeField(cloud, grid: grid, minimumOpacity: options.minimumOpacity).calmed(field.kappa) : field.kappa
        var solid = OpacityField.solid(kappa: kappa, grid: grid)
        solid.keepLargestComponent(minFraction: options.minimumPieceFraction)
        for _ in 0..<4 {
            solid.fillCavities()
            if solid.makeWellComposed() == 0 { break }
        }
        var (positions, quads) = TriangleMesh.surfaceQuads(solid, smooth: grid.blur(solid.v.map { Float($0) }))
        guard !quads.isEmpty else { return SplatMesh() }
        TriangleMesh.taubin(&positions, edges: quads.flatMap { [($0.x, $0.y), ($0.y, $0.z), ($0.z, $0.w), ($0.w, $0.x)] },
                            iterations: options.smoothingIterations)
        if options.confidenceSmoothing > 0 {
            var w = hazeWeights(cloud, grid: grid, at: positions, minimumOpacity: options.minimumOpacity)
            // spikes (a vertex far off its neighbours' mean, relative to the local edge length) are smoothed
            // wherever they are: the voxel solid leaves a few where haze meets an opaque part
            var sum = [SIMD3<Double>](repeating: .zero, count: positions.count), cnt = [Double](repeating: 0, count: positions.count)
            var edge = [Double](repeating: 0, count: positions.count)
            for q in quads { for k in 0..<4 {
                let a = Int(q[k]), b = Int(q[(k + 1) % 4]), l = simd_length(positions[a] - positions[b])
                sum[a] += positions[b]; sum[b] += positions[a]; cnt[a] += 1; cnt[b] += 1; edge[a] += l; edge[b] += l
            } }
            for i in positions.indices where cnt[i] > 0 {
                let off = simd_length(sum[i] / cnt[i] - positions[i]) / max(edge[i] / cnt[i], 1e-9)
                if off > 0.35 { w[i] = 1 }
            }
            TriangleMesh.taubin(&positions, edges: quads.flatMap { [($0.x, $0.y), ($0.y, $0.z), ($0.z, $0.w), ($0.w, $0.x)] },
                                iterations: options.confidenceSmoothing, mu: MeshExtractionOptions.hazeMu, weights: w)
        }
        if options.edgeAwareSmoothing > 0 {
            let haze = hazeWeights(cloud, grid: grid, at: positions, minimumOpacity: options.minimumOpacity)
            EdgeAwareSmoothing.run(&positions, faces: quads, iterations: options.edgeAwareSmoothing, weights: haze.map { 1 - $0 })
        }
        // colours: κ-weighted, spread a little so vertices just outside the opaque layer still find them
        let colorSum = grid.blur(grid.blur(field.color)), weight = grid.blur(grid.blur(field.kappa))
        var normals = [SIMD3<Float>](repeating: .zero, count: positions.count)
        for q in quads {
            let p = [q.x, q.y, q.z, q.w].map { positions[Int($0)] }
            let nrm = SIMD3<Float>(simd_cross(p[2] - p[0], p[3] - p[1]))
            for v in [q.x, q.y, q.z, q.w] { normals[Int(v)] += nrm }
        }
        var mesh = SplatMesh()
        mesh.quads = quads.map { SIMD4<UInt32>(truncatingIfNeeded: $0) }
        mesh.positions.reserveCapacity(positions.count)
        for (i, p) in positions.enumerated() {
            let g = SIMD3<Float>(p)
            mesh.positions.append(SplatMesh.yUp(grid.position(g)))
            let len = simd_length(normals[i])
            mesh.normals.append(SplatMesh.yUp(len > 0 ? normals[i] / len : SIMD3(0, 0, 1)))
            let w = SurfaceNets.sample(weight, grid, g)
            mesh.colors.append(w > 1e-6 ? simd_clamp(SurfaceNets.sample(colorSum, grid, g) / w, .zero, SIMD3(repeating: 1))
                                        : SIMD3(repeating: 0.5))
        }
        if options.colorFromOutside { mesh.colors = colorsSeenFromOutside(cloud, mesh: mesh, fallback: mesh.colors, cell: grid.cell) }
        return mesh
    }
}

extension MeshExtraction {
    /// Per vertex, `SplatRayColor.seen` along the vertex normal (export frame); `fallback` where nothing is hit.
    static func colorsSeenFromOutside(_ cloud: GaussianCloud, mesh: SplatMesh, fallback: [SIMD3<Float>], cell: Float) -> [SIMD3<Float>] {
        let splat = SplatRayColor(cloud)
        let poly = PolyMesh(mesh)
        let bvh = poly.bvh()
        let (lo, hi) = poly.bounds
        let diag = simd_length(hi - lo), far = 0.5 * diag
        var out = fallback
        let p = mesh.positions, nrm = mesh.normals
        out.withUnsafeMutableBufferPointer { buf in
            DispatchQueue.concurrentPerform(iterations: 64) { chunk in
                let scratch = SplatRayColor.Scratch(splat)
                for i in stride(from: chunk, to: p.count, by: 64) {
                    let n = nrm[i]
                    let o = bvh.raycast(p[i] + n * (0.5 * cell), n, maxDistance: far).map { 0.5 * $0.distance } ?? far
                    let s = splat.seen(at: p[i], normal: n, out: o, inside: 0.1 * diag, scratch: scratch)
                    if s.alpha > 0.05 { buf[i] = s.color }
                }
            }
        }
        return out
    }

    /// Per vertex (grid coordinates): `HazeField.weight`.
    static func hazeWeights(_ cloud: GaussianCloud, grid: Grid, at positions: [SIMD3<Double>], minimumOpacity: Float) -> [Double] {
        let haze = HazeField(cloud, grid: grid, minimumOpacity: minimumOpacity)
        return positions.map { Double(haze.weight(grid: SIMD3<Float>($0))) }
    }
}

/// Where the splat is only a faint haze, i.e. what the model guessed rather than saw: per point, 1 where every
/// Gaussian within ~3 cells is faint (peak opacity ≤ 0.2), 0 where one reaches 0.6 (what the image showed is
/// ≥ 0.7), linear between.
struct HazeField: Sendable {
    let grid: Grid
    let peak: [Float]

    init(_ cloud: GaussianCloud, grid: Grid, minimumOpacity: Float) {
        self.grid = grid
        var peak = [Float](repeating: 0, count: grid.count)
        for i in 0..<cloud.count where cloud.opacity[i] >= minimumOpacity {
            let p = SIMD3(cloud.xyz[3 * i], cloud.xyz[3 * i + 1], cloud.xyz[3 * i + 2])
            let g = ((p - grid.origin) / grid.cell).rounded(.toNearestOrAwayFromZero)
            let c = SIMD3<Int>(Int(g.x), Int(g.y), Int(g.z))
            guard c.x >= 0, c.y >= 0, c.z >= 0, c.x < grid.dims.x, c.y < grid.dims.y, c.z < grid.dims.z else { continue }
            let k = grid.index(c.x, c.y, c.z)
            peak[k] = max(peak[k], cloud.opacity[i])
        }
        // max filter, radius 3 cells, separable
        for axis in 0..<3 {
            let src = peak
            let d = grid.dims, step = [1, d.x, d.x * d.y][axis], len = [d.x, d.y, d.z][axis]
            for k in 0..<grid.count {
                let pos = axis == 0 ? k % d.x : (axis == 1 ? (k / d.x) % d.y : k / (d.x * d.y))
                var m = src[k]
                for o in -3...3 where o != 0 && pos + o >= 0 && pos + o < len { m = max(m, src[k + o * step]) }
                peak[k] = m
            }
        }
        self.peak = grid.blur(peak)
    }

    /// The same, on its own grid (192 cells, as the default extraction).
    init(_ cloud: GaussianCloud, resolution: Int = 192, minimumOpacity: Float = MeshExtractionOptions().minimumOpacity) {
        let n = max(16, resolution)
        let grid = OpacityField.grid(around: cloud, minimumOpacity: minimumOpacity, cell: { $0.max() / Float(n - 8) }, padding: 4)
            ?? Grid(dims: SIMD3(1, 1, 1), origin: .zero, cell: 1)
        self.init(cloud, grid: grid, minimumOpacity: minimumOpacity)
    }

    /// The extinction with its noise averaged out where the splat is only haze (σ ≈ 1.8 % of the longest side), and
    /// untouched where the model saw something. Done before the threshold: the half-transmittance surface of a noisy
    /// haze is lumps and tunnels, which no smoothing of the surface takes back. The mean leaves the opaque parts out,
    /// so a core does not swell into the haze around it.
    func calmed(_ kappa: [Float]) -> [Float] {
        let w = peak.map { min(1, max(0, (0.6 - $0) / 0.4)) }
        guard w.contains(where: { $0 > 0 }) else { return kappa }
        var sum = zip(kappa, w).map { $0 * $1 }, total = w
        let sigma = 0.018 * Float(max(grid.dims.x, grid.dims.y, grid.dims.z))
        // variances add up: 1 + 4 + 9 + … cells², a few passes instead of σ²
        var spread = 1, left = sigma * sigma
        repeat {
            sum = grid.blur(sum, spread: spread); total = grid.blur(total, spread: spread)
            left -= Float(spread * spread); spread += 1
        } while left > Float(spread * spread) / 2
        var out = kappa.indices.map { i in total[i] > 1e-4 ? kappa[i] + w[i] * (sum[i] / total[i] - kappa[i]) : kappa[i] }
        // a surface that reached the edge of the grid would be left open there
        let d = grid.dims
        for z in 0..<d.z { for y in 0..<d.y { for x in 0..<d.x where min(x, y, z) < 2 || x >= d.x - 2 || y >= d.y - 2 || z >= d.z - 2 {
            out[grid.index(x, y, z)] = 0
        } } }
        return out
    }
    /// Empty cells `calmed` needs around the Gaussians, on top of the usual padding.
    static let margin = 8

    func weight(grid g: SIMD3<Float>) -> Float { min(1, max(0, (0.6 - SurfaceNets.sample(peak, grid, g)) / 0.4)) }

    /// At a point of the export frame (y-up, `SplatMesh.yUp`).
    func weight(export p: SIMD3<Float>) -> Float { weight(grid: (SIMD3(p.x, -p.z, p.y) - grid.origin) / grid.cell) }
}

struct Grid {
    let dims: SIMD3<Int>
    let origin: SIMD3<Float>
    let cell: Float
    var count: Int { dims.x * dims.y * dims.z }

    func index(_ x: Int, _ y: Int, _ z: Int) -> Int { (z * dims.y + y) * dims.x + x }

    /// World position of grid sample (x, y, z) (samples sit at cell corners of the dual grid).
    func position(_ v: SIMD3<Float>) -> SIMD3<Float> { origin + v * cell }

    func trilinear(_ p: SIMD3<Float>, _ body: (Int, Float) -> Void) {
        let g = (p - origin) / cell
        let b = SIMD3<Int>(Int(g.x.rounded(.down)), Int(g.y.rounded(.down)), Int(g.z.rounded(.down)))
        let f = g - SIMD3<Float>(Float(b.x), Float(b.y), Float(b.z))
        for dz in 0...1 { for dy in 0...1 { for dx in 0...1 {
            let x = b.x + dx, y = b.y + dy, z = b.z + dz
            guard x >= 0, y >= 0, z >= 0, x < dims.x, y < dims.y, z < dims.z else { continue }
            let w = (dx == 0 ? 1 - f.x : f.x) * (dy == 0 ? 1 - f.y : f.y) * (dz == 0 ? 1 - f.z : f.z)
            body(index(x, y, z), w)
        } } }
    }

    /// Separable [1, 4, 6, 4, 1]/16 blur (≈ Gaussian, σ ≈ 1 cell) along x, y, z; slices in parallel.
    /// `spread`: distance between the samples, for a blur `spread` times wider (after the narrower ones).
    func blur<T: BlurValue>(_ a: [T], spread: Int = 1) -> [T] {
        let k: [Float] = [1, 4, 6, 4, 1].map { $0 / 16 }
        var src = a, dst = a
        let (nx, ny, nz) = (dims.x, dims.y, dims.z)
        for axis in 0..<3 {
            let stride = axis == 0 ? 1 : (axis == 1 ? nx : nx * ny)
            let len = axis == 0 ? nx : (axis == 1 ? ny : nz)
            src.withUnsafeBufferPointer { inp in
                dst.withUnsafeMutableBufferPointer { outBuf in
                    let out = outBuf.baseAddress!
                    DispatchQueue.concurrentPerform(iterations: nz) { z in
                        for y in 0..<ny { for x in 0..<nx {
                            let i = (z * ny + y) * nx + x
                            let c = axis == 0 ? x : (axis == 1 ? y : z)
                            var acc = T.zero
                            for t in -2...2 where c + t * spread >= 0 && c + t * spread < len { acc = acc + inp[i + t * spread * stride].scaled(k[t + 2]) }
                            out[i] = acc
                        } }
                    }
                }
            }
            swap(&src, &dst)
        }
        return src
    }
}

protocol BlurValue { static var zero: Self { get }; static func + (a: Self, b: Self) -> Self; func scaled(_ s: Float) -> Self }
extension Float: BlurValue { func scaled(_ s: Float) -> Float { self * s } }
extension SIMD3: BlurValue where Scalar == Float { func scaled(_ s: Float) -> SIMD3<Float> { self * s } }
