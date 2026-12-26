// IdolResult.swift - a generated object and its outputs (PLY, USDZ, GLB)
// Copyright 2026 Vincent Gourbin

import CoreGraphics
import Foundation
import SperidCore

/// Everything a generation produced. Plain values: safe to pass between tasks and actors.
public struct IdolResult: Sendable {
    /// The 3D Gaussians (activated values, object z-up in [-0.5, 0.5]³).
    public let cloud: GaussianCloud
    /// The 1024² image the model saw (background removed, cropped, on black).
    public let preprocessed: RGBAImage
    /// The camera the model predicted for the input image.
    public let camera: CameraPose
    public let settings: IdolSettings
    /// The seed actually used (drawn when `settings.seed` was nil).
    public let seed: UInt64
    /// Seconds per stage: preprocess, encode, denoise, decode.
    public let timings: [String: Double]
    /// How a second generation, from a picture of the back, was fused in (`fused(withBack:)`); nil: one picture.
    public internal(set) var fusion: SplatFusionReport?

    init(cloud: GaussianCloud, preprocessed: RGBAImage, camera: CameraPose, settings: IdolSettings, seed: UInt64, timings: [String: Double]) {
        self.cloud = cloud; self.preprocessed = preprocessed; self.camera = camera
        self.settings = settings; self.seed = seed; self.timings = timings
    }

    /// This object with the back of `back`, a generation from a picture of the same object taken from behind (half
    /// a turn, same framing): real volume on both sides, in the splat and in every mesh made from it. When the two
    /// do not match (`fusion.isReliable` false, or nil: nothing to compare), the splat stays this one.
    public func fused(withBack back: IdolResult) -> IdolResult {
        guard let f = SplatFusion.fuse(front: cloud, camera: camera, back: back.cloud, backCamera: back.camera) else { return self }
        var out = IdolResult(cloud: f.report.isReliable ? f.cloud : cloud, preprocessed: preprocessed, camera: camera,
                             settings: settings, seed: seed, timings: timings.merging(back.timings, uniquingKeysWith: +))
        out.fusion = f.report
        return out
    }

    /// Standard 3DGS binary PLY (what SuperSplat, Blender 5.3, the SDK read).
    public func plyData() -> Data { PLYWriter.data(cloud) }
    public func writePLY(to url: URL) throws { try PLYWriter.write(cloud, to: url) }

    /// A coloured mesh of the object (density grid + surface nets, y-up, about 1 m).
    public func mesh(options: MeshExtractionOptions = .init()) -> SplatMesh { MeshExtraction.extract(cloud, options: options) }
    /// Textured mesh for AR Quick Look, RealityKit, Reality Composer (passes `usdchecker --arkit`): ~20k triangles
    /// with baked colour and normal maps (`ARMeshOptions`); `lowPoly: nil` writes the dense mesh (before G-7).
    /// `backView`: a picture of the object's back (same framing, plain background or transparent — e.g. an image
    /// model asked to turn `preprocessed` half a turn) colours what the model only guessed; returns how well it
    /// matched (`BackViewReport.isReliable`). Colour only: the shape of the back stays the model's.
    @discardableResult
    public func writeUSDZ(to url: URL, options: MeshExtractionOptions = .init(), lowPoly: ARMeshOptions? = .init(),
                          backView: RGBAImage? = nil) throws -> BackViewReport? {
        let back = backView.map { backViewInput($0) }
        if let lowPoly { return try ARMesh.writeUSDZ(cloud, to: url, extraction: options, options: lowPoly, backView: back) }
        let dense = try ARMesh.dense(cloud, extraction: options, backView: back)
        try USDZWriter.write(dense.mesh, to: url)
        return dense.report
    }
    /// Mesh with vertex colours for Blender, three.js, Unity (`backView`: as `writeUSDZ`).
    @discardableResult
    public func writeGLB(to url: URL, options: MeshExtractionOptions = .init(), backView: RGBAImage? = nil) throws -> BackViewReport? {
        let dense = try ARMesh.dense(cloud, extraction: options, backView: backView.map { backViewInput($0) })
        try GLBWriter.write(dense.mesh, to: url)
        return dense.report
    }

    /// The back view with this generation's camera and input picture.
    public func backViewInput(_ image: RGBAImage) -> BackView { BackView(image: image, camera: camera, input: preprocessed) }

    /// A closed, solid, single-piece mesh in millimetres for a 3D printer (see `PrintOptions`), or nil when no
    /// matter survives the clean-up. Check `report.isPrintable`.
    public func printMesh(options: PrintOptions = .init()) -> PrintMesh? { PrintPreparation.prepare(cloud, options: options) }
    /// Binary STL for a slicer (millimetres, z up, standing on the bed). Returns the checks made on it.
    @discardableResult
    public func writeSTL(to url: URL, options: PrintOptions = .init()) throws -> PrintReport {
        guard let mesh = printMesh(options: options) else { throw SperidError.invalidRequest("no matter left to print") }
        try STLWriter.write(mesh, to: url)
        return mesh.report
    }

    /// `<name>.ply`, `<name>_input.png`, `<name>_camera.json`, like `python -m idol.sample`.
    public func write(to folder: URL, name: String) throws {
        try IdolOutput(cloud: cloud, preprocessed: preprocessed, camera: camera, timings: timings).write(to: folder, name: name)
    }

    public var preprocessedCGImage: CGImage { preprocessed.cgImage(premultipliedOnBlack: true) }
}
