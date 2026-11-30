// ScheduleAndSamplerTests.swift - Euler grid and systematic resampling
// Copyright 2026 Vincent Gourbin

import Foundation
import MLX
import Testing
@testable import IdolCore

@Suite("FlowSchedule")
struct FlowScheduleTests {
    // numpy: t = linspace(1, 0, steps + 1); t = r t / (1 + (r - 1) t)
    @Test func turboGridMatchesNumpy() {
        let s = FlowSchedule(steps: 5, rescaleT: 3)
        let expected = [1.0, 0.9230769230769231, 0.818181818181818, 0.6666666666666666, 0.4285714285714285, 0.0]
        for (a, b) in zip(s.timesteps, expected) { #expect(abs(a - b) < 1e-12) }
        #expect(s.networkTime(0) == 1000)
    }

    @Test func defaultGridMatchesNumpy() {
        let s = FlowSchedule(steps: 50, rescaleT: 3)
        #expect(s.timesteps.count == 51)
        #expect(abs(s.timesteps[1] - 0.9932432432432432) < 1e-12)
        #expect(abs(s.timesteps[5] - 0.9642857142857144) < 1e-12)
        #expect(s.timesteps.last == 0)
    }

    @Test func turboPhaseSwitchesAtOneHalf() {
        let s = FlowSchedule(steps: 5, rescaleT: 3)
        #expect((0..<5).map { s.turboPhase($0) } == [.slow, .slow, .slow, .slow, .fast])
    }
}

@Suite("SystematicSampler")
struct SystematicSamplerTests {
    @Test func preservesTheCount() {
        for n in [1, 7, 32, 1000, 262_144] {
            let out = SystematicSampler.split(probabilities: [0.1, 0.2, 0, 0.3, 0.05, 0.05, 0.2, 0.1],
                                              count: n, offset: 0.37)
            #expect(out.reduce(0, +) == n)
            #expect(out[2] == 0)  // a zero-probability child never receives a point
        }
    }

    @Test func isStratified() {
        // 1000 points over [0.5, 0.25, 0.25]: each bin gets its share ± 1
        let out = SystematicSampler.split(probabilities: [0.5, 0.25, 0.25], count: 1000, offset: 0.5)
        #expect(abs(out[0] - 500) <= 1 && abs(out[1] - 250) <= 1 && abs(out[2] - 250) <= 1)
    }

    @Test func zeroRowIsUniform() {
        // numpy: searchsorted([.25, .5, .75, 1], (0.5 + arange(8)) / 8) → bincount [2, 2, 2, 2]
        #expect(SystematicSampler.split(probabilities: [0, 0, 0, 0], count: 8, offset: 0.5) == [2, 2, 2, 2])
        // offset 0 puts u = 0.25 on a boundary: side='left' sends it to bin 0 → [3, 2, 2, 1]
        #expect(SystematicSampler.split(probabilities: [0, 0, 0, 0], count: 8, offset: 0) == [3, 2, 2, 1])
    }
}

@Suite("FlowIntegrator")
struct FlowIntegratorTests {
    /// dx/dt = λx from t = 1 to 0 on the rescaled grid (r = 3): x(0) = x(1)·e^(−λ). Final error at `steps`.
    func error(_ integrator: FlowSampler.Integrator, steps: Int, lambda: Float = 1.5) -> Double {
        let s = FlowSchedule(steps: steps, rescaleT: 3)
        var x = MLXArray([Float(1)])
        var previous: (velocity: MLXArray, dt: Float)?
        for i in 0..<steps {
            let (t, next) = s.interval(i)
            let v = lambda * x, dt = Float(t - next)
            x = FlowSampler.advance(x, velocity: v, previous: previous, dt: dt, integrator: integrator)
            previous = (v, dt)
        }
        return abs(Double(x.item(Float.self)) - Foundation.exp(-Double(lambda)))
    }

    @Test func eulerIsFirstOrderAndAB2SecondOrder() {
        let euler = error(.euler, steps: 16) / error(.euler, steps: 32)
        let ab2 = error(.ab2, steps: 16) / error(.ab2, steps: 32)
        #expect(euler > 1.8 && euler < 2.3)
        #expect(ab2 > 3.4 && ab2 < 4.6)
        #expect(error(.ab2, steps: 16) < error(.euler, steps: 16) / 5)
    }

    @Test func eulerStepIsUnchangedAndAB2StartsWithIt() {
        let x = MLXArray([Float(0.3), -1.2]), v = MLXArray([Float(2.5), 0.7]), dt: Float = 0.037
        let reference = (x - v * dt).asArray(Float.self)
        #expect(FlowSampler.advance(x, velocity: v, previous: (v * 9, 0.01), dt: dt, integrator: .euler).asArray(Float.self) == reference)
        #expect(FlowSampler.advance(x, velocity: v, previous: nil, dt: dt, integrator: .ab2).asArray(Float.self) == reference)
    }
}
