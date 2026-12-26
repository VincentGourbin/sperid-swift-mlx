// StudioModel.swift - state of Idol Studio: settings like the Space, the pipeline, one generation at a time
// Copyright 2026 Vincent Gourbin

import AppKit
import Foundation
import IdolCore
import Observation
import IdolUI
import SperidCore

@Observable
@MainActor
final class StudioModel {
    static let gaussianChoices = [65_536, 131_072, 262_144, 524_288, 1_048_576]

    // settings (the Space's defaults)
    var mode: IdolCropMode = .synthetic
    var steps = 50
    var cfg = 3.0
    var rescaleT = 3.0
    var seed: UInt64 = 42
    var randomSeed = false
    var numGaussians = 262_144
    /// idol-turbo: 5 guidance-free steps (≈ 20× fewer evaluations than the 50-step base with CFG).
    var turbo = true

    var inputURL: URL?
    var inputImage: NSImage?
    var presets: [ExamplePreset] = []
    var thumbnails: [String: NSImage] = [:]

    var status = "Loading the models…"
    var stage: IdolStage?
    var fraction = 0.0
    var busy = false
    var ready = false
    var cloud: GaussianCloud?
    var cloudVersion = 0
    var lastOutputFolder: URL?
    /// The current splat's input camera and picture (from the generation, or `<name>_camera.json` /
    /// `<name>_input.png` next to an opened .ply): needed to place a back view.
    var camera: CameraPose?
    var inputPicture: RGBAImage?
    /// Optional picture of the object's back, blended into the USDZ / GLB exports where the model only guessed.
    var backViewURL: URL?
    var backViewImage: NSImage?
    var timings = ""

    let root = ModelsDirectory.resolve()
    /// The public API (`IdolEngine`): its own MLX thread, async generation, cancellation by task.
    private var engine: IdolEngine?
    private var task: Task<Void, Never>?

    func start() {
        // `idol-studio path/to/file.ply` shows that file right away (also how the viewer is checked from a script)
        if let ply = CommandLine.arguments.dropFirst().first(where: { $0.hasSuffix(".ply") }) {
            openPLY(URL(fileURLWithPath: ply))
        }
        Task {
            do {
                let start = Date()
                let missing = IdolModels.status(modelsDirectory: root)
                if !missing.isComplete {
                    status = String(format: "Downloading %.1f GB of weights…", Double(missing.missingBytes) / 1e9)
                    try await IdolModels.download(modelsDirectory: root)
                }
                engine = try await IdolEngine.load(modelsDirectory: root)
                ready = true
                status = String(format: "Ready (models loaded in %.0f s)", Date().timeIntervalSince(start))
            } catch {
                status = "Could not load the models: \(error.localizedDescription)"
            }
        }
        Task { await loadExamples() }
    }

    func loadExamples() async {
        do {
            presets = try await ExampleStore.load(root: root)
            for p in presets {
                if let url = try? await ExampleStore.image(p, root: root), let img = NSImage(contentsOf: url) {
                    thumbnails[p.id] = img
                }
            }
        } catch { status = "Examples unavailable: \(error.localizedDescription)" }
    }

    func open(_ url: URL) {
        inputURL = url
        inputImage = NSImage(contentsOf: url)
    }

    func pick(_ p: ExamplePreset) {
        Task {
            if let url = try? await ExampleStore.image(p, root: root) { open(url) }
            mode = IdolCropMode(rawValue: p.mode) ?? .synthetic
            steps = p.steps; cfg = p.cfg; rescaleT = p.rescaleT; seed = p.seed; randomSeed = false
            numGaussians = p.numGaussians
        }
    }

    func cancel() { task?.cancel() }

    /// Extracts the mesh of the current splat and writes it as .glb, .usdz or a printable .stl (by extension).
    func exportMesh(to url: URL, print options: PrintOptions = .init()) {
        guard let cloud else { return }
        status = "Exporting \(url.lastPathComponent)…"
        let snapshot = cloud
        let back: BackView?
        if let backViewURL, let camera, let image = try? RGBAImage(contentsOf: backViewURL) {
            back = BackView(image: image, camera: camera, input: inputPicture)
        } else { back = nil }
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                if url.pathExtension.lowercased() == "stl" {
                    guard let mesh = PrintPreparation.prepare(snapshot, options: options) else {
                        throw SperidError.invalidRequest("no matter left to print")
                    }
                    try STLWriter.write(mesh, to: url)
                    let r = mesh.report
                    let text = String(format: "Exported %@ — %.0f × %.0f × %.0f mm, %@", url.lastPathComponent,
                                      r.sizeMM.x, r.sizeMM.y, r.sizeMM.z, r.isPrintable ? "printable" : "NOT printable: \(r)")
                    Task { @MainActor in self.status = text }
                    return
                }
                let triangles: Int
                var report: BackViewReport?
                if url.pathExtension.lowercased() == "glb" {
                    let dense = try ARMesh.dense(snapshot, backView: back)
                    try GLBWriter.write(dense.mesh, to: url)
                    triangles = dense.mesh.triangleCount; report = dense.report
                } else {
                    let dense = PolyMesh(MeshExtraction.extract(snapshot))
                    let views = try back.map { b -> [ViewProjector] in
                        guard let r = ViewProjection.prepare(b, dense: dense, cloud: snapshot) else {
                            throw SperidError.invalidRequest("back view: no object found in the picture")
                        }
                        report = r.report
                        return r.views
                    } ?? []
                    let low = ARMesh.make(snapshot, dense: dense, views: views)       // light, textured (G-7)
                    try TexturedUSDZWriter.write(low, to: url)
                    triangles = low.triangleCount
                }
                var text = "Exported \(url.lastPathComponent) (\(triangles) triangles)"
                if let report {
                    text += String(format: report.isReliable ? " — back view matched (%.2f)" : " — back view matched poorly (%.2f): same object and framing?",
                                   report.overlap)
                }
                Task { @MainActor [text] in self.status = text }
            } catch {
                Task { @MainActor in self.status = "Export failed: \(error.localizedDescription)" }
            }
        }
    }

    /// A picture of the back for the next exports; needs the input camera (a generation, or an opened .ply with
    /// its `_camera.json`).
    func setBackView(_ url: URL) {
        guard camera != nil else { status = "A back view needs the input camera (<name>_camera.json next to the .ply)"; return }
        backViewURL = url
        backViewImage = NSImage(contentsOf: url)
        status = "Back view set: the USDZ / GLB exports will use it"
    }

    func clearBackView() { backViewURL = nil; backViewImage = nil }

    /// Generates the object again from the back picture and fuses it into the current splat (`SplatFusion`).
    func rebuildBack() {
        guard let url = backViewURL, let engine, let front = cloud, let camera, !busy else { return }
        let settings = IdolSettings(mode: mode, seed: seed, turbo: turbo, steps: steps, guidance: cfg, timeShift: rescaleT, gaussians: numGaussians)
        busy = true
        status = "Generating the back…"
        task = Task {
            do {
                let back = try await engine.generate(.url(url), settings: settings) { p in
                    Task { @MainActor in self.stage = p.stage; self.fraction = p.fraction }
                }
                let fused = await Task.detached { SplatFusion.fuse(front: front, camera: camera, back: back.cloud, backCamera: back.camera) }.value
                if let fused, fused.report.isReliable {
                    cloud = fused.cloud; cloudVersion += 1; clearBackView()
                    status = "Back rebuilt (\(fused.report))"
                } else {
                    status = "The back does not match this object: nothing changed" + (fused.map { " (\($0.report))" } ?? "")
                }
            } catch is CancellationError {
                status = "Cancelled"
            } catch {
                status = "Failed: \(error.localizedDescription)"
            }
            busy = false; stage = nil
        }
    }

    /// Shows any 3DGS .ply (Idol's, the Python SDK's, other tools').
    func openPLY(_ url: URL) {
        do {
            cloud = try PLYReader.read(url); cloudVersion += 1
            let stem = url.deletingPathExtension().path
            camera = (try? Data(contentsOf: URL(fileURLWithPath: stem + "_camera.json"))).flatMap { try? JSONDecoder().decode(CameraPose.self, from: $0) }
            inputPicture = try? RGBAImage(contentsOf: URL(fileURLWithPath: stem + "_input.png"))
            clearBackView()
            timings = "\(url.lastPathComponent) · \(cloud!.count) Gaussians"
        } catch { status = "Could not read \(url.lastPathComponent): \(error.localizedDescription)" }
    }

    /// Debug toggle for RealityKit's (undocumented) quaternion order: redraw with the other layout.
    func flipQuaternionOrder() {
        if #available(macOS 27.0, *) { SplatEntity.wFirst.toggle() }
        cloudVersion += 1
        status = "Quaternion order: \(quaternionOrderLabel)"
    }

    var quaternionOrderLabel: String {
        if #available(macOS 27.0, *) { return SplatEntity.wFirst ? "w, x, y, z" : "x, y, z, w" }
        return "-"
    }

    func generate() {
        guard let url = inputURL, let engine, !busy else { return }
        let settings = IdolSettings(mode: mode, seed: randomSeed ? nil : seed, turbo: turbo, steps: steps,
                                    guidance: cfg, timeShift: rescaleT, gaussians: numGaussians)
        busy = true
        status = "Generating…"
        let root = root
        task = Task {
            do {
                let result = try await engine.generate(.url(url), settings: settings) { p in
                    Task { @MainActor in self.stage = p.stage; self.fraction = p.fraction }
                }
                seed = result.seed
                let folder = root.appendingPathComponent("idol-studio-outputs")
                try result.write(to: folder, name: url.deletingPathExtension().lastPathComponent + "-seed\(result.seed)")
                let t = result.timings
                timings = String(format: "%d Gaussians · %@ · encode %.1f s · denoise %.0f s · decode %.1f s",
                                 result.cloud.count, settings.turbo ? "turbo 5 steps" : "\(settings.steps) steps",
                                 t["encode"] ?? 0, t["denoise"] ?? 0, t["decode"] ?? 0)
                camera = result.camera; inputPicture = result.preprocessed; clearBackView()
                cloud = result.cloud; cloudVersion += 1; lastOutputFolder = folder; status = "Done"
            } catch is CancellationError {
                status = "Cancelled"
            } catch {
                status = "Failed: \(error.localizedDescription)"
            }
            busy = false; stage = nil
        }
    }
}
