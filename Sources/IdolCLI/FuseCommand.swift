// FuseCommand.swift - `idol fuse`: the front of one splat, the back of another → one splat
// Copyright 2026 Vincent Gourbin

import ArgumentParser
import Foundation
import IdolCore

struct FuseCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "fuse",
        abstract: "Fuse two generations of one object, from its front and from its back, into one splat with real volume on both sides.")

    @Option(help: "Splat generated from the front picture (.ply, with its <name>_camera.json).") var front: String
    @Option(help: "Splat generated from the back picture (.ply, with its <name>_camera.json).") var back: String
    @Option(help: "Output .ply (the front's camera and input picture are copied next to it).") var out: String

    func run() throws {
        func load(_ path: String) throws -> (GaussianCloud, CameraPose) {
            let url = URL(fileURLWithPath: path), json = url.deletingPathExtension().path + "_camera.json"
            return (try PLYReader.read(url), try JSONDecoder().decode(CameraPose.self, from: Data(contentsOf: URL(fileURLWithPath: json))))
        }
        let start = Date()
        let (a, cameraA) = try load(front), (b, cameraB) = try load(back)
        guard let (cloud, report) = SplatFusion.fuse(front: a, camera: cameraA, back: b, backCamera: cameraB) else {
            throw ValidationError("no object found in one of the splats")
        }
        let url = URL(fileURLWithPath: out)
        try PLYWriter.write(cloud, to: url)
        let from = URL(fileURLWithPath: front).deletingPathExtension().path, to = url.deletingPathExtension().path
        for suffix in ["_camera.json", "_input.png"] where FileManager.default.fileExists(atPath: from + suffix) {
            try Data(contentsOf: URL(fileURLWithPath: from + suffix)).write(to: URL(fileURLWithPath: to + suffix))
        }
        print(String(format: "FUSE OK (%.1f s): %d Gaussians, %@ → %@", Date().timeIntervalSince(start), cloud.count, report.description, out))
        if !report.isReliable { print("warning: the two generations match poorly: same object, pictures half a turn apart?") }
    }
}
