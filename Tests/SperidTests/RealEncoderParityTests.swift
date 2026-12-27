// RealEncoderParityTests.swift - DINOv3 and the FLUX.2 VAE encoder on the avocado (tier 2)
// Copyright 2026 Vincent Gourbin
// Needs $SPERID_MODELS_DIR/parity/encoders_avocado.safetensors (Scripts/reference/encoder_fixtures.py).

import Foundation
import MLX
import Testing
@testable import IdolCore
@testable import SperidCore

enum RealEncoderFixture {
    static let url = RealFixtures.root.appendingPathComponent("parity/encoders_avocado.safetensors")
    static var available: Bool { FileManager.default.fileExists(atPath: url.path) }
    nonisolated(unsafe) static let arrays: [String: MLXArray] = (try? loadArrays(url: url)) ?? [:]
}

@Suite("RealEncoderParity", .serialized, .enabled(if: RealEncoderFixture.available))
struct RealEncoderParityTests {
    static func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
        (sqrt(sum(square(a.asType(.float32) - b))) / sqrt(sum(square(b)))).item(Float.self)
    }

    /// Mean per-token cosine similarity (plan/10-tests: ≥ 0.999 for DINOv3 in bf16).
    static func meanCosine(_ a: MLXArray, _ b: MLXArray) -> Float {
        let a = a.asType(.float32), b = b.asType(.float32)
        let num = sum(a * b, axis: -1)
        let den = sqrt(sum(a * a, axis: -1)) * sqrt(sum(b * b, axis: -1))
        return mean(num / maximum(den, MLXArray(Float(1e-12)))).item(Float.self)
    }

    @Test(arguments: [DType.float32, DType.bfloat16])
    func dinov3Matches(dtype: DType) throws {
        let model = try DINOv3.load(url: EncoderWeights.dinov3(modelsDirectory: RealFixtures.root), computeDType: dtype)
        let f = RealEncoderFixture.arrays
        let tokens = model.tokens(f["pixels"]!)
        let ref32 = f["dino32_tokens"]!
        let r = Self.relL2(tokens, ref32), cosine = Self.meanCosine(tokens, ref32)
        let python = Self.relL2(f["feature1_bf16"]!, ref32)
        print("REALENC dinov3 \(dtype) vs fp32: relL2 \(r) cos \(cosine) | python bf16 relL2 \(python)")
        if dtype == .float32 { #expect(r < 1e-3) } else { #expect(r <= 1.5 * python && cosine >= 0.999) }
    }

    @Test(arguments: [DType.float32, DType.bfloat16])
    func fluxVAEMatches(dtype: DType) throws {
        let vae = try FluxVAEEncoder.load(url: EncoderWeights.flux2VAE(modelsDirectory: RealFixtures.root), computeDType: dtype)
        let f = RealEncoderFixture.arrays
        let (meanNHWC, logvarNHWC) = vae.moments(f["pixels"]!, sdkInput: false)  // vae32_mean: plain fp32 input
        let rm = Self.relL2(meanNHWC.transposed(0, 3, 1, 2), f["vae32_mean"]!)
        let rv = Self.relL2(logvarNHWC.transposed(0, 3, 1, 2), f["vae32_logvar"]!)
        let tokens = vae.tokens(f["pixels"]!, noise: f["vae_noise"]!)
        let rt = Self.relL2(tokens, f["vae32_feature2"]!)
        let python = Self.relL2(f["feature2_bf16"]!, f["vae32_feature2"]!)
        print("REALENC vae \(dtype) vs fp32: mean \(rm) logvar \(rv) feature2 \(rt) | python bf16 feature2 \(python)")
        // fp32 is the default and the gate; bf16 is reported (2.5e-2, the SDK's bf16 0.95e-2): not used
        if dtype == .float32 { #expect(rm < 1e-3 && rv < 1e-3 && rt < 1e-3) } else { #expect(rt < 5e-2) }
    }
}

/// The pinned Apache-2.0 VAE file against the `FLUX.2-dev` one the SDK reads (needs both under the models directory).
enum VAESourceFixture {
    static let pinned = IdolWeights.flux2VAE.localURL(in: RealFixtures.root)
    static let dev = RealFixtures.root.appendingPathComponent("black-forest-labs/FLUX.2-dev/vae/diffusion_pytorch_model.safetensors")
    static var available: Bool {
        [pinned, dev].allSatisfy { FileManager.default.fileExists(atPath: $0.path) }
    }
}

@Suite("RealVAESource", .serialized, .enabled(if: VAESourceFixture.available))
struct RealVAESourceTests {
    @Test func pinnedEncoderEqualsFlux2Dev() throws {
        let a = try FluxVAEEncoder.load(url: VAESourceFixture.pinned), b = try FluxVAEEncoder.load(url: VAESourceFixture.dev)
        let reference = Dictionary(uniqueKeysWithValues: b.parameters().flattened())
        let parameters = a.parameters().flattened()
        #expect(parameters.count == 110 && reference.count == 110)
        for (key, value) in parameters {
            let other = try #require(reference[key])
            #expect(value.shape == other.shape && arrayEqual(value, other).item(Bool.self), "\(key)")
        }
        let pixels = MLXRandom.uniform(low: 0, high: 1, [1, 3, 256, 256], key: MLXRandom.key(1))
        let noise = MLXRandom.normal([1, 32, 32, 32], key: MLXRandom.key(2))
        #expect(arrayEqual(a.tokens(pixels, noise: noise), b.tokens(pixels, noise: noise)).item(Bool.self))
    }
}
