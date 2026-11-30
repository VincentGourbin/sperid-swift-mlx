// FlowSampler.swift - Euler integration with classifier-free guidance (`idol/sampler.py`)
// Copyright 2026 Vincent Gourbin

import Foundation
import MLX
import SperidCore

/// The image condition of one object: DINOv3 tokens [1, Lc, 1280] and FLUX.2 VAE tokens [1, Lc, 128].
public struct IdolCondition {
    public let feature1: MLXArray
    public let feature2: MLXArray

    public init(feature1: MLXArray, feature2: MLXArray) {
        self.feature1 = feature1
        self.feature2 = feature2
    }

    /// The negative condition: zeros **before** the projections, so both biases still apply (pitfall 9).
    public var negative: IdolCondition {
        IdolCondition(feature1: MLXArray.zeros(like: feature1), feature2: MLXArray.zeros(like: feature2))
    }
}

public enum FlowSampler {
    /// How a step turns the guided velocity into the next sample. Both cost one guided velocity per step.
    public enum Integrator: String, CaseIterable, Sendable {
        /// `x ← x − v_n·h_n`: the reference (`sampler.py`), the default.
        case euler
        /// Adams–Bashforth 2 on the non-uniform grid (an extension of this port, after yue2-mlx-swift 1.11.0):
        /// `x ← x − h_n·((1 + r/2)·v_n − (r/2)·v_{n−1})`, r = h_n / h_{n−1}; the first step is Euler.
        /// Second order at the same cost per step, so it may reach Euler's result in fewer steps.
        case ab2
    }

    public enum Guidance: Sendable {
        /// cond and neg as one batch-2 forward (more memory, one dispatch).
        case batched
        /// two batch-1 forwards per step.
        case sequential
    }

    /// From noise (t = 1) to data (t = 0): `x ← x − v·(t − t_next)` on both the latent and the camera,
    /// v = (1 + w)·v(cond) − w·v(neg) when w > 0. One synchronisation per step (IT-2); cancellation is
    /// checked before every step and throws `CancellationError`.
    public static func sample(denoiser: IdolDenoiser, latentNoise: MLXArray, cameraNoise: MLXArray,
                              condition: IdolCondition, schedule: FlowSchedule, cfgStrength: Double,
                              guidance: Guidance = .sequential, integrator: Integrator = .euler,
                              turbo: TurboPhaseState? = nil,
                              isCancelled: () -> Bool = { false },
                              observe: (_ step: Int, _ latent: MLXArray, _ camera: MLXArray) -> Void = { _, _, _ in })
        throws -> (latent: MLXArray, camera: MLXArray) {
        var x = latentNoise.asType(.float32)
        var cam = cameraNoise.asType(.float32)
        let neg = condition.negative
        let w = Float(cfgStrength)
        var previous: (vx: MLXArray, vc: MLXArray, dt: Float)?
        for i in 0..<schedule.steps {
            if isCancelled() { throw CancellationError() }
            let stepStart = IdolProfiling.now()
            let (t, next) = schedule.interval(i)
            // idol-turbo: the slow expert while t ≥ 0.5, the fast one below (`turbo.py`)
            turbo?.phase = schedule.turboPhase(i)
            let netT = MLXArray([schedule.networkTime(i)])
            var vx: MLXArray, vc: MLXArray
            if w > 0, guidance == .batched {
                let v = denoiser(latent: concatenated([x, x], axis: 0), camera: concatenated([cam, cam], axis: 0),
                                 t: concatenated([netT, netT], axis: 0),
                                 feature1: concatenated([condition.feature1, neg.feature1], axis: 0),
                                 feature2: concatenated([condition.feature2, neg.feature2], axis: 0))
                vx = (1 + w) * v.latent[0..<1] - w * v.latent[1..<2]
                vc = (1 + w) * v.camera[0..<1] - w * v.camera[1..<2]
            } else {
                let v = denoiser(latent: x, camera: cam, t: netT, feature1: condition.feature1, feature2: condition.feature2)
                (vx, vc) = (v.latent, v.camera)
                if w > 0 {
                    // Evaluate the conditional pass on its own so a cancel can land between the two forwards
                    // (halves the latency in `.quality`); same kernels, bit-identical result.
                    eval(vx, vc)
                    if isCancelled() { throw CancellationError() }
                    let u = denoiser(latent: x, camera: cam, t: netT, feature1: neg.feature1, feature2: neg.feature2)
                    vx = (1 + w) * vx - w * u.latent
                    vc = (1 + w) * vc - w * u.camera
                }
            }
            let dt = Float(t - next)
            x = advance(x, velocity: vx, previous: previous.map { ($0.vx, $0.dt) }, dt: dt, integrator: integrator)
            cam = advance(cam, velocity: vc, previous: previous.map { ($0.vc, $0.dt) }, dt: dt, integrator: integrator)
            eval(x, cam)
            if integrator == .ab2 { previous = (vx, vc, dt) }
            IdolProfiling.step(i, of: schedule.steps, since: stepStart)
            observe(i, x, cam)
        }
        return (x, cam)
    }

    /// One step from t to t − dt. Euler is exactly `x − v·dt` (bit-identical to the loop before AB2);
    /// AB2 needs the previous step's velocity and width, and falls back to Euler without them.
    public static func advance(_ x: MLXArray, velocity v: MLXArray, previous: (velocity: MLXArray, dt: Float)?,
                               dt: Float, integrator: Integrator) -> MLXArray {
        guard integrator == .ab2, let p = previous else { return x - v * dt }
        let half = dt / p.dt / 2
        return x - ((1 + half) * v - half * p.velocity) * dt
    }
}
