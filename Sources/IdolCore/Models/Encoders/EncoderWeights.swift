// EncoderWeights.swift - where the two image encoders live on this machine
// Copyright 2026 Vincent Gourbin

import Foundation
import SperidCore

/// DINOv3 comes from Meta's gated repository (accepted terms, HF_TOKEN), the FLUX.2 VAE from Black Forest Labs'
/// ungated Apache-2.0 one (same encoder values as the `FLUX.2-dev` file the SDK reads).
/// They are resolved in the models directory first (`<root>/<repo>/<path>`), then in the Hugging Face cache.
public enum EncoderWeights {
    public static let dinov3Repo = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    public static let flux2Repo = IdolWeights.flux2VAE.repoID
    public static let dinov3File = "model.safetensors"
    public static let flux2VAEFile = IdolWeights.flux2VAE.path

    public static func locate(repo: String, file: String, modelsDirectory: URL,
                              environment: [String: String] = ProcessInfo.processInfo.environment) -> URL? {
        let direct = modelsDirectory.appendingPathComponent(repo).appendingPathComponent(file)
        if FileManager.default.fileExists(atPath: direct.path) { return direct }
        let hub = environment["HF_HUB_CACHE"].map { URL(fileURLWithPath: $0) }
            ?? environment["HF_HOME"].map { URL(fileURLWithPath: $0).appendingPathComponent("hub") }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/hub")
        let snapshots = hub.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
            .appendingPathComponent("snapshots")
        let revisions = (try? FileManager.default.contentsOfDirectory(atPath: snapshots.path)) ?? []
        for revision in revisions.sorted() {
            let url = snapshots.appendingPathComponent(revision).appendingPathComponent(file)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        return nil
    }

    public static func dinov3(modelsDirectory: URL) throws -> URL {
        guard let url = locate(repo: dinov3Repo, file: dinov3File, modelsDirectory: modelsDirectory) else {
            throw SperidError.missingFile("\(dinov3Repo)/\(dinov3File) (gated: accept the terms, then `hf download \(dinov3Repo)`)")
        }
        return url
    }

    public static func flux2VAE(modelsDirectory: URL) throws -> URL {
        guard let url = locate(repo: flux2Repo, file: flux2VAEFile, modelsDirectory: modelsDirectory) else {
            throw SperidError.missingFile("\(flux2Repo)/\(flux2VAEFile) (`idol download`, or `hf download \(flux2Repo) \(flux2VAEFile)`)")
        }
        return url
    }
}
