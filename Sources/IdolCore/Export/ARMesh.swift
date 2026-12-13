// ARMesh.swift - the default USDZ: a light textured mesh (decimated, unwrapped, colour and normals baked)
// Copyright 2026 Vincent Gourbin

import Foundation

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
    public static func make(_ cloud: GaussianCloud?, dense: PolyMesh, options: ARMeshOptions = .init()) -> PolyMesh {
        var low = options.quads > 0 ? QuadRemesh.remesh(dense, options: .init(quads: options.quads))
                                    : LowPoly.decimate(dense, targetTriangles: options.triangles)
        _ = UVAtlas.unwrap(&low, options: .init(size: options.textureSize))
        TextureBake.bake(&low, dense: dense, cloud: cloud, options: .init(size: options.textureSize, normalMap: options.normalMap))
        return low
    }

    /// The USDZ for AR Quick Look / RealityKit (passes `usdchecker --arkit`).
    public static func writeUSDZ(_ cloud: GaussianCloud, to url: URL, extraction: MeshExtractionOptions = .init(),
                                 options: ARMeshOptions = .init()) throws {
        let dense = PolyMesh(MeshExtraction.extract(cloud, options: extraction))
        try TexturedUSDZWriter.write(make(cloud, dense: dense, options: options), to: url)
    }
}
