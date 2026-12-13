// ExportCommand.swift - `idol export`: a 3DGS .ply → mesh .glb / .usdz, printable .stl
// Copyright 2026 Vincent Gourbin

import ArgumentParser
import Foundation
import simd
import IdolCore

struct ExportCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "export", abstract: "Extract a mesh from a splat (.ply): coloured .glb / .usdz, printable .stl.")

    @Option(help: "Input 3DGS .ply.") var ply: String
    @Option(help: "Output .glb (Blender, three.js, Unity…).") var glb: String?
    @Option(help: "Output .usdz (Quick Look, AR, Reality Composer).") var usdz: String?
    @Option(help: "Grid resolution (cells per axis).") var resolution = 192
    @Option(help: "Real-time / AR mesh: decimate the --glb/--usdz/--obj surface to this many triangles, textured (0: dense). Default: 20000 for --usdz, dense for --glb/--obj.") var lowpoly: Int?
    @Option(help: "Animation mesh: all quads (about this many), welded, textured; .usdz and .obj keep the quads (.glb triangulates).") var quads = 0
    @Option(help: "Texture size (texels) of the baked low-poly mesh.") var textureSize = 2048
    @Option(help: "AR: real height in metres of the --glb/--usdz/--obj mesh, standing on y = 0 (0: model units, as before).") var heightM: Double = 0
    @Option(help: "Material roughness of --glb/--usdz/--obj meshes: 1 matte; ~0.3-0.5 for glazed or varnished objects.") var roughness: Float = 1
    @Option(help: "Extra smoothing passes where the splat is only a faint haze (the invented back); 0: off.") var hazeSmoothing = 200
    @Flag(help: "Print a quality audit of every mesh written (defects, topology, distance to the dense surface).") var audit = false
    @OptionGroup var print3D: PrintArguments

    @Option(help: "Output .obj (+ .mtl and textures with --lowpoly; vertex colours otherwise). Keeps quads.") var obj: String?
    @Flag(help: "With --lowpoly: no normal map.") var noNormalMap = false
    @Option(help: "A picture of the object's back (e.g. made by an image model from the input image, same framing, plain background or transparent): colours the parts the splat only guessed.") var backView: String?
    @Option(help: "With --back-view: the input camera (default: <ply name>_camera.json next to the .ply).") var camera: String?
    @Option(help: "With --back-view: the input picture, to refine the camera (default: <ply name>_input.png next to the .ply, when present).") var inputImage: String?

    func run() throws {
        guard glb != nil || usdz != nil || obj != nil || print3D.stl != nil else { throw ValidationError("give --glb, --usdz, --obj and/or --stl") }
        let start = Date()
        let cloud = try PLYReader.read(URL(fileURLWithPath: ply))
        if let stl = print3D.stl {
            let printed = try print3D.write(cloud, to: URL(fileURLWithPath: stl))
            if audit { print("audit STL: \(MeshAudit.measure(PolyMesh(printed)))") }
        }
        guard glb != nil || usdz != nil || obj != nil else { return }
        var extraction = MeshExtractionOptions(resolution: resolution)
        extraction.confidenceSmoothing = hazeSmoothing
        var mesh = MeshExtraction.extract(cloud, options: extraction)
        print(String(format: "mesh: %d vertices, %d triangles (%.1f s)", mesh.positions.count, mesh.triangleCount, Date().timeIntervalSince(start)))
        if audit { print("audit surface: \(MeshAudit.measure(PolyMesh(mesh)))") }
        let views = try extraViews(cloud, dense: PolyMesh(mesh))
        if !views.isEmpty {
            var poly = PolyMesh(mesh)
            ViewProjection.apply(views, to: &poly, cloud: cloud)
            mesh.colors = poly.colors
        }
        if (lowpoly ?? 0) > 0 && quads > 0 { throw ValidationError("--lowpoly or --quads, not both") }
        // which outputs get the light textured mesh: all with --quads or --lowpoly N; only the USDZ by default
        let lowUSDZ = quads > 0 || (lowpoly ?? ARMeshOptions().triangles) > 0
        let lowOther = quads > 0 || (lowpoly ?? 0) > 0
        let denseOut = (glb != nil && !lowOther) || (obj != nil && !lowOther) || (usdz != nil && !lowUSDZ)
        if denseOut {
            // scaled after extraction (and after the bake below, which reads the splat in model units)
            var scaled = mesh
            if heightM > 0 { scaled.positions = MeshPipeline.realScale(mesh.positions, heightM: Float(heightM)) }
            if let glb, !lowOther { try GLBWriter.write(scaled, to: URL(fileURLWithPath: glb), roughness: roughness); print("GLB → \(glb)") }
            if let usdz, !lowUSDZ { try USDZWriter.write(scaled, to: URL(fileURLWithPath: usdz), roughness: roughness); print("USDZ → \(usdz)") }
            if let obj, !lowOther { try OBJWriter.write(PolyMesh(scaled), to: URL(fileURLWithPath: obj)); print("OBJ → \(obj)") }
        }
        if (usdz != nil && lowUSDZ) || ((glb != nil || obj != nil) && lowOther) {
            var low = try MeshPipeline.lowPoly(cloud, dense: PolyMesh(mesh), triangles: lowpoly ?? ARMeshOptions().triangles, quads: quads,
                                               textureSize: textureSize, normalMap: !noNormalMap, audit: audit, views: views)
            if heightM > 0 { low.positions = MeshPipeline.realScale(low.positions, heightM: Float(heightM)) }
            if let glb, lowOther { try TexturedGLBWriter.write(low, to: URL(fileURLWithPath: glb), roughness: roughness); print("GLB → \(glb)") }
            if let usdz, lowUSDZ { try TexturedUSDZWriter.write(low, to: URL(fileURLWithPath: usdz), roughness: roughness); print("USDZ → \(usdz)") }
            if let obj, lowOther { try OBJWriter.write(low, to: URL(fileURLWithPath: obj)); print("OBJ → \(obj)") }
        }
        print(String(format: "EXPORT OK in %.1f s", Date().timeIntervalSince(start)))
    }

    /// `--back-view`: the input camera (refined on the input picture when there is one), turned half a turn.
    func extraViews(_ cloud: GaussianCloud, dense: PolyMesh) throws -> [ViewProjector] {
        guard let backView else { return [] }
        let plyURL = URL(fileURLWithPath: ply)
        let stem = plyURL.deletingPathExtension().path
        let cameraURL = URL(fileURLWithPath: camera ?? stem + "_camera.json")
        guard FileManager.default.fileExists(atPath: cameraURL.path) else {
            throw ValidationError("--back-view needs the input camera: --camera file.json (idol generate writes <name>_camera.json)")
        }
        let pose = try JSONDecoder().decode(CameraPose.self, from: Data(contentsOf: cameraURL))
        var cam = (yaw: Float(pose.yaw), pitch: Float(pose.pitch))
        let inputPath = inputImage ?? stem + "_input.png"
        if FileManager.default.fileExists(atPath: inputPath) {
            let t = Date()
            cam = ViewProjection.refineCamera(yaw: cam.yaw, pitch: cam.pitch, input: try RGBAImage(contentsOf: URL(fileURLWithPath: inputPath)), dense: dense)
            print(String(format: "camera refined on the input picture: yaw %.1f° → %.1f°, pitch %.1f° → %.1f° (%.1f s)",
                         pose.yaw * 180 / .pi, Double(cam.yaw) * 180 / .pi, pose.pitch * 180 / .pi, Double(cam.pitch) * 180 / .pi, Date().timeIntervalSince(t)))
        }
        let t = Date()
        let views = ViewProjection.prepare([.back(of: cam, image: try RGBAImage(contentsOf: URL(fileURLWithPath: backView)))], dense: dense, cloud: cloud)
        guard let v = views.first else { throw ValidationError("--back-view: no object found in the picture") }
        print(String(format: "back view registered: silhouette overlap %.2f, colour gain (%.2f, %.2f, %.2f) (%.1f s)",
                     v.iou, v.gain.x, v.gain.y, v.gain.z, Date().timeIntervalSince(t)))
        if v.iou < 0.8 { print("warning: the back view's silhouette matches the model's poorly (\(String(format: "%.2f", v.iou))): same object, same framing?") }
        return views
    }
}

/// The textured real-time mesh, step by step with timings.
enum MeshPipeline {
    /// Uniform scale so the height (y) is `heightM` metres, then a shift so the lowest point stands on y = 0 and the
    /// footprint is centred on x = z = 0 (AR Quick Look places the origin on the detected floor).
    static func realScale(_ p: [SIMD3<Float>], heightM: Float) -> [SIMD3<Float>] {
        guard let first = p.first else { return p }
        var lo = first, hi = first
        for v in p { lo = simd_min(lo, v); hi = simd_max(hi, v) }
        let s = heightM / max(hi.y - lo.y, 1e-9)
        let foot = SIMD3((lo.x + hi.x) / 2, lo.y, (lo.z + hi.z) / 2)
        return p.map { ($0 - foot) * s }
    }

    static func lowPoly(_ cloud: GaussianCloud, dense: PolyMesh, triangles: Int, quads: Int, textureSize: Int, normalMap: Bool, audit: Bool,
                        views: [ViewProjector] = []) throws -> PolyMesh {
        var t = Date()
        var low = quads > 0 ? QuadRemesh.remesh(dense, options: .init(quads: quads)) : LowPoly.decimate(dense, targetTriangles: triangles)
        print(String(format: "%@: %d faces, %d quads (%.1f s)", quads > 0 ? "quad mesh" : "low poly", low.faces.count, low.quadCount, Date().timeIntervalSince(t)))
        if audit { print("audit low poly: \(MeshAudit.measure(low, reference: dense))") }
        t = Date()
        let charts = UVAtlas.unwrap(&low, options: .init(size: textureSize))
        print(String(format: "UV atlas (%.1f s): %@", Date().timeIntervalSince(t),
                     UVAtlas.measure(low, size: textureSize, charts: Int((charts.max() ?? -1) + 1)).description))
        t = Date()
        var bake = TextureBake.Options(size: textureSize, normalMap: normalMap)
        bake.views = views
        TextureBake.bake(&low, dense: dense, cloud: cloud, options: bake)
        print(String(format: "bake %d² (%.1f s)", textureSize, Date().timeIntervalSince(t)))
        return low
    }
}

/// `--stl` and its print settings, shared by `export` and `generate`.
struct PrintArguments: ParsableArguments {
    @Option(help: "Output .stl for a 3D printer (closed, solid, one piece, millimetres).") var stl: String?
    @Option(help: "Printed height in mm.") var height: Float = 100
    @Option(help: "Minimum wall / part thickness in mm.") var thickness: Float = 1.2
    @Option(help: "Base: flat (cut flat) | plinth (slab under the object) | none.") var base = "flat"
    @Option(help: "Maximum triangles (quadric decimation; 0: none).") var maxTriangles = 200_000
    @Option(help: "Clean-up grid cells over the object's height (finer pits the surface).") var cells: Int?
    @Option(help: "Gaussians below this opacity are ignored for the print solid.") var printMinOpacity: Float?
    @Option(help: "Taubin smoothing passes (removes the voxel steps).") var smoothing: Int?
    @Flag(help: "Thicken thin parts without closing the gaps between parts (fingers stay apart).") var keepGaps = false

    static var defaults: PrintArguments { try! PrintArguments.parse([]) }

    var options: PrintOptions {
        get throws {
            let b: PrintOptions.Base
            switch base {
            case "flat": b = .flat
            case "plinth": b = .plinth
            case "none": b = .none
            default: throw ValidationError("--base flat | plinth | none")
            }
            var o = PrintOptions(heightMM: height, minThicknessMM: thickness, base: b, maxTriangles: maxTriangles)
            if let cells { o.gridCells = cells }
            if let printMinOpacity { o.minimumOpacity = printMinOpacity }
            if let smoothing { o.smoothingIterations = smoothing }
            o.keepGaps = keepGaps
            return o
        }
    }

    @discardableResult
    func write(_ cloud: GaussianCloud, to url: URL) throws -> PrintMesh {
        let start = Date()
        guard let mesh = PrintPreparation.prepare(cloud, options: try options) else { throw ValidationError("no matter left to print") }
        try STLWriter.write(mesh, to: url)
        print(String(format: "STL → %@ (%.1f s): %@", url.path, Date().timeIntervalSince(start), mesh.report.description))
        return mesh
    }
}
