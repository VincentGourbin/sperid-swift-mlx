// ARMesh.swift - the default USDZ: a light textured mesh (decimated, unwrapped, colour and normals baked)
// Copyright 2026 Vincent Gourbin

import Foundation
import SperidCore

/// What `idol export --usdz`, `idol generate --usdz`, `IdolResult.writeUSDZ` and the Studio write by default
/// since G-7: ~20k triangles, a 2048² colour texture baked from the Gaussians and a normal map baked from the
/// dense surface (the shape's detail without its weight). `--lowpoly 0` / `lowPoly: nil` gives the dense mesh.
public struct ARMeshOptions: Sendable {
    public var triangles = 20_000
    /// > 0: an all-quad mesh of about this many faces instead (animation).
    public var quads = 0
    public var textureSize = 2048
    public var normalMap = true
    public init(triangles: Int = 20_000, quads: Int = 0, textureSize: Int = 2048, normalMap: Bool = true) {
        self.triangles = triangles; self.quads = quads; self.textureSize = textureSize; self.normalMap = normalMap
    }
}

public enum ARMesh {
    /// Decimate (or quad-remesh) `dense`, unwrap, bake. Without a cloud the colour comes from the dense mesh.
    /// `views` (see `ViewProjection.prepare`) colour what the model only guessed.
    public static func make(_ cloud: GaussianCloud?, dense: PolyMesh, options: ARMeshOptions = .init(),
                            views: [ViewProjector] = []) -> PolyMesh {
        var low = options.quads > 0 ? QuadRemesh.remesh(dense, options: .init(quads: options.quads))
                                    : LowPoly.decimate(dense, targetTriangles: options.triangles)
        _ = UVAtlas.unwrap(&low, options: .init(size: options.textureSize))
        var bake = TextureBake.Options(size: options.textureSize, normalMap: options.normalMap)
        bake.views = views
        TextureBake.bake(&low, dense: dense, cloud: cloud, options: bake)
        return low
    }

    /// The USDZ for AR Quick Look / RealityKit (passes `usdchecker --arkit`).
    /// With `backView`, the picture of the back colours what the model only guessed; its registration is returned.
    @discardableResult
    public static func writeUSDZ(_ cloud: GaussianCloud, to url: URL, extraction: MeshExtractionOptions = .init(),
                                 options: ARMeshOptions = .init(), backView: BackView? = nil) throws -> BackViewReport? {
        let dense = PolyMesh(MeshExtraction.extract(cloud, options: extraction))
        let back = try backView.map { try registered($0, dense: dense, cloud: cloud) }
        try TexturedUSDZWriter.write(make(cloud, dense: dense, options: options, views: back?.views ?? []), to: url)
        return back?.report
    }

    /// The dense mesh with vertex colours (GLB, dense USDZ), the back view blended in when given.
    public static func dense(_ cloud: GaussianCloud, extraction: MeshExtractionOptions = .init(),
                             backView: BackView? = nil) throws -> (mesh: SplatMesh, report: BackViewReport?) {
        var mesh = MeshExtraction.extract(cloud, options: extraction)
        guard let backView else { return (mesh, nil) }
        var poly = PolyMesh(mesh)
        let back = try registered(backView, dense: poly, cloud: cloud)
        ViewProjection.apply(back.views, to: &poly, cloud: cloud)
        mesh.colors = poly.colors
        return (mesh, back.report)
    }

    static func registered(_ back: BackView, dense: PolyMesh, cloud: GaussianCloud) throws -> (views: [ViewProjector], report: BackViewReport) {
        guard let r = ViewProjection.prepare(back, dense: dense, cloud: cloud) else {
            throw SperidError.invalidRequest("back view: no object found in the picture")
        }
        return r
    }
}
