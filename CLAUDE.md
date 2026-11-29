# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
Swift MLX port of the Speri Labs models, starting with **Idol** (`speridlabs/idol`, Apache-2.0): one image → BiRefNet cut-out → DINOv3 ViT-H+/16 + FLUX.2 VAE tokens → `LatentSeqMMFlowModel` rectified flow (8192 latent tokens + camera) → octree anchors → 32 Gaussians per anchor → standard 3DGS `.ply`, plus mesh exports (USDZ, GLB, printable STL). Every milestone through Jalon 5 (`idol-turbo`: phase LoRAs, 5 guidance-free steps) is validated; `iris-3b` / `iris-z` are planned only (`plan/15-famille-sperid.md`). Current state: `tasks/STATE.md`, `CHANGELOG.md`.
**PLAN.md is the porting spec** (a table of contents into `plan/`) — read `plan/02.x` (architecture facts) and `plan/11-pieges.md` (pitfall checklist) before touching model code. Upstream reference: https://github.com/speridlabs/idol-sdk @ `8db7003` (`reference/idol-sdk`, created by `Scripts/link-references.sh`).

## Build & Run
mlx-swift is a validated range `0.31.6..<0.33.0` (host apps such as Fluxforge Studio pin 0.31.6 exact); widen it only after the full real-weight run. Build with `xcodebuild`, NOT `swift build` (SPM binaries cannot find MLX's `default.metallib`):
```bash
Scripts/check-build.sh               # Release `idol` → .xcodebuild/Build/Products/Release/idol (log: .local-runs/build.log)
Scripts/check-build.sh idol-studio   # the macOS 27 app
B=.xcodebuild/Build/Products/Release
$B/idol info                         # pinned weights vs local copies (header contracts)
$B/idol generate --turbo --image photo.jpg --mode real --out outputs --usdz --glb --stl
$B/idol export --ply in.ply --usdz out.usdz
```
`swift build` is for compile checks only. Every `check-*.sh` script prints its verdict on the last line and writes its full log under `.local-runs/`. All CLI commands: `docs/CLI.md`.

## Tests and parity
- `Scripts/check-tests.sh` runs everything; `Scripts/check-tests.sh ConfigTests` runs one suite (it becomes `-only-testing:SperidTests/<arg>`, and a filter that matches nothing is reported as a failure). Under the hood it calls `Scripts/run-tests.sh`: serial swift-testing (there is an ABBA deadlock in mlx-swift between compiled functions and vjp), a wall-clock watchdog, and every `SPERID_*` variable relayed as `TEST_RUNNER_SPERID_*`.
- Tiers: weight-free (`Tiny*Tests`, unit tests: always green), checkpoint-backed (`Real*Tests.swift`, skipped unless `SPERID_MODELS_DIR` is set, e.g. `SPERID_MODELS_DIR=~/Library/Caches/models Scripts/check-tests.sh RealDecoderParityTests`), end-to-end (gallery images).
- `xcodebuild test` relaunches crashed workers and still prints ✔, so trust `xcrun xctest` instead.
- `Scripts/check-parity.sh decode|denoise`: tier-2 parity of the Release binary against the Python fixtures (`idol parity`).
- `Scripts/check-print.sh cloud.ply … [-- export options]`: printability judged by a real slicer (PrusaSlicer CLI through the `slicer-judge` skill, `SLICER_JUDGE=<skill dir>`, default `~/.claude/skills/slicer-judge`). The cloud is exported to STL, the slicer runs two passes, and a Blender sheet is rendered. Outputs go to `.local-runs/print/`. `PrintReport.isPrintable` (watertight + manifold) is not a printability verdict.
- `parity/*.safetensors` are tiny fixtures generated only by Python (`Scripts/reference/`, venv `.venv-ref` from `Scripts/reference/setup_venv.sh`). Never hand-edit them; `Scripts/check-fixtures.sh` regenerates them and diffs bit for bit.

## Model weights
`$SPERID_MODELS_DIR/<repo id>/<path>` (default `~/Library/Caches/models`), every file pinned in `IdolWeights` (revision + SHA-256); `idol info` checks local copies against their header contracts. DINOv3 and FLUX.2-dev are gated; access was **granted** on 2026-11-15 (see `docs/knowledge/decisions/weights-source.md`). This repository is **public** (since 0.3.0): never commit a local absolute path, a weight, a real fixture, a gated header or a personal image; `.local-runs/` (gitignored) holds machine-specific logs.

## Architecture
Products (`Package.swift`): `SperidCore` (Hub downloads, safetensors headers, weight contracts — shared with future Iris ports), `IdolCore` (the pipeline + public API), `IdolUI` (RealityKit 27 `SplatEntity` / `SplatView` / offscreen `SplatRenderer`), `idol` CLI (`Sources/IdolCLI`, ArgumentParser), `idol-studio` (`Sources/IdolStudio`, a local replica of the Idol HF Space). Inside `Sources/IdolCore`:
- `API/`: public surface (`IdolEngine` async + cancellable on its own `MLXThread`, `IdolModels` downloads/status, `IdolSettings` `.turbo` / `.quality`, `IdolResult` writers). Documented in `docs/API.md`: keep it in sync.
- `Pipeline/`: `IdolPipeline` chains the stages; `MemoryPolicy` bounds the MLX cache (process peak 34 → 11 GB); `Profiling`.
- `Preprocess/` (cut-out, square crop) → `Models/{BiRefNet,Encoders,Denoiser,Decoders,Layers}` → `Sampling/` (flow schedule, sampler, `NoiseSource` / `ReplayNoise`) → `Decoding/` (octree descent, Gaussian assembly) → `Output/` (`GaussianCloud`, PLY read/write, camera) → `Export/` (opacity field, voxel solid, surface nets, USDZ/GLB/STL writers, `PrintMesh`).
- `Diagnostics/`: debugging ops, not used on the main path.
Tests: `Tests/SperidTests` (one target); Python dump/fixture scripts: `Scripts/reference`.

## Key implementation facts (do not re-derive)
See `plan/02.2`–`02.8`: RoPE applied BEFORE q/k norm and on interleaved pairs in the denoiser (rotate_half in DINOv3); MultiHeadRMSNorm = L2-normalize × gamma × √64 in fp32; GELU tanh; time embedding cos-then-sin on 1000·t; uncond = zeros before the cond projections; VAE posterior is sampled, patchified 2×2, BN-normalized (eps 1e-4), 5 zero rows prepended; octree runs on the CPU with 8 GPU forwards; every random draw goes through `NoiseSource` (MLX cannot replay torch's stream). An `MLXArray` must not cross threads unevaluated: all MLX work runs on the engine's `MLXThread`.

## Performance work — read before measuring
GPU clock state moves results up to 10×: cool down before every point, A/B/B/A, control sample, judge against ±2 % spread. Profiler (`swift-mlx-profiler`, `idol profile`) first, `print` never. Before timing: `pgrep` for other GPU jobs, prequantized pack already exported, outputs under `.local-runs/bench.noindex/` (Spotlight indexes fresh files). Expected costs are in `plan/03-budget.md`; measurements in `docs/knowledge/benchmarks/` and `BENCHMARKS.md`. A lever worth < 5 % is removed, with its measurement recorded. Record durable findings in `docs/knowledge/log.md`.

## Conventions
- Language: plan, task cards and the knowledge base are in French; code, comments, `README.md`, `docs/*.md` and `CHANGELOG.md` are in English.
- User-visible changes get a `CHANGELOG.md` entry under `## Unreleased`; a bit-identical claim comes with its evidence (same PLY bytes, same parity number).
- Nothing gets published (HF upload, GitHub release, tag) without explicit approval.

## Engineering Knowledge Base
`docs/knowledge/` is an OKF bundle (index.md, log.md, decisions/, pitfalls/, benchmarks/, investigations/), in French. Read `docs/knowledge/agent-memory.md` at the start of a session.

## Execution by agents
`AGENTS.md` (French) is the executor's manual: one card (`tasks/T-x.y.md`) at a time, one `plan/` file per step, validations in order, ⛔ GATE = stop and ask in `tasks/ASK.md`.
