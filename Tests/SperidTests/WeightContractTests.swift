// WeightContractTests.swift - safetensors headers and loader contracts (no weights)
// Copyright 2026 Vincent Gourbin

import Foundation
import Testing
@testable import IdolCore
@testable import SperidCore

@Suite("WeightContract")
struct WeightContractTests {
    static func writeSafetensors(_ json: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).safetensors")
        var length = UInt64(json.utf8.count).littleEndian
        var data = Data(bytes: &length, count: 8)
        data.append(Data(json.utf8))
        try data.write(to: url)
        return url
    }

    @Test func readsAHeaderWithoutTensors() throws {
        let url = try Self.writeSafetensors(
            #"{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#)
        defer { try? FileManager.default.removeItem(at: url) }
        let h = try SafetensorsHeader(contentsOf: url)
        #expect(h.entries["a.weight"] == .init(dtype: "F32", shape: [2, 3]))
        #expect(h.metadata["format"] == "pt" && h.parameterCount == 6)
    }

    @Test func contractNamesTheFirstDifference() throws {
        let contract = WeightContract(file: "x", tensorCount: 1, anchors: ["a.weight": [2, 4]])
        let header = SafetensorsHeader(entries: ["a.weight": .init(dtype: "F32", shape: [2, 3])])
        #expect(throws: SperidError.weightMismatch("x: a.weight is [2, 3], expected [2, 4]")) {
            try contract.verify(header)
        }
    }

    /// DINOv3 is the only file that needs accepted terms; the VAE must not come back to a non-commercial repository.
    @Test func onlyDINOv3IsGated() {
        #expect(IdolModels.files().filter(\.gated).map(\.repoID) == [EncoderWeights.dinov3Repo])
    }

    /// Every encoder tensor of the pinned BFL-layout file lands on a parameter of our encoder, and none is missing.
    @Test func fluxVAEKeysCoverTheEncoder() {
        let resnet = ["norm1", "conv1", "norm2", "conv2"]
        var modules = ["encoder.conv_in", "encoder.conv_out", "encoder.norm_out", "encoder.quant_conv"]
        for level in 0..<4 {
            for block in 0..<2 { modules += resnet.map { "encoder.down.\(level).block.\(block).\($0)" } }
            if level == 1 || level == 2 { modules.append("encoder.down.\(level).block.0.nin_shortcut") }
            if level < 3 { modules.append("encoder.down.\(level).downsample.conv") }
        }
        for block in 1...2 { modules += resnet.map { "encoder.mid.block_\(block).\($0)" } }
        modules += ["norm", "q", "k", "v", "proj_out"].map { "encoder.mid.attn_1.\($0)" }
        var names = ["bn.running_mean", "bn.running_var"]
        for module in modules { names += [module + ".weight", module + ".bias"] }
        #expect(names.count == 110)
        let expected = Set(FluxVAEEncoder().parameters().flattened().map(\.0))
        #expect(Set(names.map(FluxVAEKeys.diffusers)) == expected)
        // diffusers names go through unchanged
        #expect(expected.allSatisfy { FluxVAEKeys.diffusers($0) == $0 })
    }

    @Test func pinnedFilesAreConsistent() {
        #expect(IdolWeights.idolFiles.reduce(0) { $0 + $1.size } == 3_078_981_231)
        for f in IdolWeights.idolFiles where f.path.hasSuffix(".safetensors") {
            #expect(f.sha256?.count == 64)
            #expect(f.url.absoluteString.contains(IdolWeights.idolRevision))
        }
    }
}
