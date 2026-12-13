// TextureBake.swift - high → low: colour (from the splat itself) and tangent-space normals (from the dense surface)
// Copyright 2026 Vincent Gourbin

import Foundation
import simd

public enum TextureBake {
    public struct Options: Sendable {
        public var size = 2048
        /// Bake a normal map from the dense surface.
        public var normalMap = true
        /// Rays start this far outside the low surface and go twice as far, in % of the bounding-box diagonal.
        public var rayPercent: Float = 1
        /// Colour as a viewer outside sees it (`SplatRayColor.seen`): from the next surface along the normal, through
        /// the haze, to `insidePercent` below. Off: the ±`rayPercent` slab (before Jalon 8).
        public var viewFromOutside = true
        public var insidePercent: Float = 10
        /// Extra pictures (a generated back view…), blended in where the splat is only haze.
        public var views: [ViewProjector] = []
        public init(size: Int = 2048, normalMap: Bool = true, rayPercent: Float = 1, viewFromOutside: Bool = true) {
            self.size = size; self.normalMap = normalMap; self.rayPercent = rayPercent; self.viewFromOutside = viewFromOutside
        }
    }

    /// Fills `low.baseColor` (and `low.normalMap`): for every texel, the point and normal of the low surface;
    /// a ray from outside along −normal finds the dense surface (normal map) and composites the Gaussians it
    /// crosses (colour; without a cloud, the dense mesh's vertex colours). Empty texels are filled by dilation.
    public static func bake(_ low: inout PolyMesh, dense: PolyMesh, cloud: GaussianCloud?, options: Options = .init()) {
        precondition(!low.faceUVs.isEmpty, "unwrap first")
        if low.normals.count != low.positions.count { low.computeNormals() }
        low.computeTangents()
        let size = options.size
        var denseCopy = dense
        if denseCopy.normals.count != denseCopy.positions.count { denseCopy.computeNormals() }
        let denseMesh = denseCopy
        let bvh = denseMesh.bvh()
        let (dlo, dhi) = denseMesh.bounds
        let reach = simd_length(dhi - dlo) * options.rayPercent / 100
        let splat = cloud.map { SplatRayColor($0) }
        let diag = simd_length(dhi - dlo)
        let haze = (cloud != nil && !options.views.isEmpty) ? HazeField(cloud!) : nil
        if ProcessInfo.processInfo.environment["IDOL_PRINT_TIMING"] != nil { print("  bake index built") }
        // texel → (face triangle corners, barycentrics)
        struct Sample { var texel: Int32; var p: SIMD3<Float>; var n: SIMD3<Float>; var t: SIMD4<Float> }
        var samples: [Sample] = []
        for (f, q) in low.faces.enumerated() {
            let u = low.faceUVs[f]
            for (i, j, k) in (q.w >= 0 ? [(0, 1, 2), (0, 2, 3)] : [(0, 1, 2)]) {
                let c = [i, j, k]
                let tx = c.map { SIMD2<Float>(low.uvs[Int(u[$0])].x, 1 - low.uvs[Int(u[$0])].y) * Float(size) }
                let area = (tx[1] - tx[0]).x * (tx[2] - tx[0]).y - (tx[1] - tx[0]).y * (tx[2] - tx[0]).x
                guard abs(area) > 1e-12 else { continue }
                UVAtlas.rasterize(tx[0], tx[1], tx[2], size: size) { texel in
                    let pc = SIMD2(Float(texel % size) + 0.5, Float(texel / size) + 0.5)
                    func e(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float { ((b - a).x * (pc - a).y - (b - a).y * (pc - a).x) / area }
                    let w = SIMD3(e(tx[1], tx[2]), e(tx[2], tx[0]), e(tx[0], tx[1]))
                    var p = SIMD3<Float>.zero, n = p, t = SIMD4<Float>.zero
                    for m in 0..<3 {
                        p += w[m] * low.positions[Int(q[c[m]])]
                        n += w[m] * low.normals[Int(q[c[m]])]
                        t += w[m] * low.tangents[Int(u[c[m]])]
                    }
                    samples.append(Sample(texel: Int32(texel), p: p, n: simd_normalize(n), t: t))
                }
            }
        }
        var clock = Date()
        let timing = ProcessInfo.processInfo.environment["IDOL_PRINT_TIMING"] != nil
        func lap(_ s: String) { if timing { print(String(format: "  bake %@ %.2f s", s, Date().timeIntervalSince(clock))) }; clock = Date() }
        lap("rasterise \(samples.count) texels")
        var color = [SIMD4<Float>](repeating: .zero, count: size * size)     // w: filled
        var normal = [SIMD4<Float>](repeating: .zero, count: options.normalMap ? size * size : 0)
        color.withUnsafeMutableBufferPointer { cb in normal.withUnsafeMutableBufferPointer { nb in
            let chunks = 256, per = (samples.count + chunks - 1) / chunks
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                let scratch = splat.map { SplatRayColor.Scratch($0) }
                for s in min(samples.count, chunk * per)..<min(samples.count, (chunk + 1) * per) {
                    let sm = samples[s]
                    let start = sm.p + sm.n * reach
                    let hit = bvh.raycast(start, -sm.n, maxDistance: 2 * reach)
                    var dn = sm.n, dc = SIMD3<Float>(repeating: 0.5)
                    // a hit on a surface facing away (another part, the inside of a fold) is not this point's:
                    // fall back on the closest point of the dense surface
                    func normalAt(_ h: MeshBVH.Hit) -> SIMD3<Float> {
                        let tri = bvh.triangles[h.triangle]
                        return simd_normalize(h.bary.x * denseMesh.normals[Int(tri.x)] + h.bary.y * denseMesh.normals[Int(tri.y)] + h.bary.z * denseMesh.normals[Int(tri.z)])
                    }
                    var best = hit
                    var surface = sm.p
                    if let h = hit, simd_dot(normalAt(h), sm.n) < 0.2 { best = bvh.closest(to: sm.p, maxDistance: reach) }
                    if let h = best, simd_dot(normalAt(h), sm.n) < 0.2 { best = nil }
                    if let h = best {
                        let tri = bvh.triangles[h.triangle]
                        dn = normalAt(h)
                        surface = h.bary.x * denseMesh.positions[Int(tri.x)] + h.bary.y * denseMesh.positions[Int(tri.y)] + h.bary.z * denseMesh.positions[Int(tri.z)]
                        if !denseMesh.colors.isEmpty {
                            dc = h.bary.x * denseMesh.colors[Int(tri.x)] + h.bary.y * denseMesh.colors[Int(tri.y)] + h.bary.z * denseMesh.colors[Int(tri.z)]
                        }
                    }
                    if let splat {
                        let c: SIMD3<Float>, a: Float
                        if options.viewFromOutside {
                            let far = 0.5 * diag
                            let out = bvh.raycast(sm.p + sm.n * (0.02 * reach), sm.n, maxDistance: far).map { 0.5 * $0.distance } ?? far
                            (c, a) = splat.seen(at: sm.p, normal: sm.n, out: out, inside: options.insidePercent / 100 * diag, scratch: scratch!)
                        } else {
                            (c, a) = splat.color(from: start, direction: -sm.n, length: 2 * reach, scratch: scratch)
                        }
                        if a > 0.05 { dc = c }
                    }
                    if let haze {
                        dc = ViewProjection.blend(dc, at: surface, normal: dn, views: options.views, haze: haze, bvh: bvh, epsilon: 0.002 * diag)
                        // the picture now carries the detail there: the guessed relief (haze) is flattened
                        let h = haze.weight(export: surface)
                        dn = simd_normalize(dn * (1 - h) + sm.n * h)
                    }
                    cb[Int(sm.texel)] = SIMD4(dc, 1)
                    if options.normalMap {
                        let tt = SIMD3(sm.t.x, sm.t.y, sm.t.z)
                        let tg = simd_normalize(tt - sm.n * simd_dot(sm.n, tt))
                        let bt = (sm.t.w < 0 ? -1 : 1) * simd_cross(sm.n, tg)
                        let local = SIMD3(simd_dot(dn, tg), simd_dot(dn, bt), simd_dot(dn, sm.n))
                        nb[Int(sm.texel)] = SIMD4(simd_normalize(local), 1)
                    }
                }
            }
        } }
        lap("rays")
        low.baseColor = image(dilate(color, size: size), size: size) { $0 }
        lap("dilate colour")
        if options.normalMap {
            low.normalMap = image(dilate(normal, size: size, fallback: SIMD3(0, 0, 1)), size: size) { $0 * 0.5 + 0.5 }
        }
    }

    /// Empty texels take the mean of their filled 8-neighbours, ring by ring (16 rings), then `fallback`.
    static func dilate(_ a: [SIMD4<Float>], size: Int, rings: Int = 16, fallback: SIMD3<Float> = SIMD3(repeating: 0.5)) -> [SIMD4<Float>] {
        var cur = a
        for _ in 0..<rings {
            var next = cur, changed = false
            for y in 0..<size { for x in 0..<size where cur[y * size + x].w == 0 {
                var s = SIMD3<Float>.zero, n: Float = 0
                for dy in -1...1 { for dx in -1...1 {
                    let xx = x + dx, yy = y + dy
                    guard xx >= 0, yy >= 0, xx < size, yy < size else { continue }
                    let v = cur[yy * size + xx]
                    if v.w > 0 { s += SIMD3(v.x, v.y, v.z); n += 1 }
                } }
                if n > 0 { next[y * size + x] = SIMD4(s / n, 1); changed = true }
            } }
            cur = next
            if !changed { break }
        }
        return cur.map { $0.w > 0 ? $0 : SIMD4(fallback, 1) }
    }

    static func image(_ a: [SIMD4<Float>], size: Int, _ encode: (SIMD3<Float>) -> SIMD3<Float>) -> RGBAImage {
        var img = RGBAImage(width: size, height: size)
        for (i, v) in a.enumerated() {
            let c = simd_clamp(encode(SIMD3(v.x, v.y, v.z)), .zero, SIMD3(repeating: 1)) * 255
            img.pixels[4 * i] = UInt8(c.x.rounded()); img.pixels[4 * i + 1] = UInt8(c.y.rounded())
            img.pixels[4 * i + 2] = UInt8(c.z.rounded()); img.pixels[4 * i + 3] = 255
        }
        return img
    }
}
