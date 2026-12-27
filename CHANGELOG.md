# Changelog

## 0.5.1 — 2026-12-27

- **The FLUX.2 VAE comes from an Apache-2.0 repository** (requested by Fluxforge Studio): `IdolWeights.flux2VAE` is now `black-forest-labs/FLUX.2-small-decoder`, ungated, instead of `FLUX.2-dev` (FLUX Non-Commercial License). The encoder tensors Idol reads are identical bit for bit, so outputs do not change. DINOv3 is the only gated file left. An existing installation downloads one 250 MB file; the old `black-forest-labs/FLUX.2-dev/vae` is no longer read and can be deleted if nothing else uses it.

## 0.5.0 — 2026-12-26

- **`SplatView` opens on the right side, framed, in the right colours** (reported by Fluxforge Studio). New optional `camera:` (`IdolResult.camera`, or a saved `_camera.json`): the first view faces the side of the input image; without it, a three-quarter front view instead of the profile. The object spans 85 % of the frame in the tighter direction, whatever the view's aspect. RealityView's default tone mapping darkened the splat: now flat, the colours match `SplatRenderer`'s picture. Scroll and pinch zoom, drag turns the object around its own centre (macOS, iOS). `SplatView(cloud:id:)` still compiles; visionOS is unchanged.
- **Back view in the API and Idol Studio.** `IdolResult.writeUSDZ` / `writeGLB(…backView:)` take a picture of the back and use the result's camera and input picture; they return a `BackViewReport` (silhouette overlap, refined camera). For any splat: `BackView` + `ARMesh.writeUSDZ(…backView:)` / `ARMesh.dense`. Idol Studio: Export ▸ Back view picture… (needs the camera: a generation, or a .ply with its `_camera.json`). Colour only.
- **Two pictures, one object: real volume at the back.** `IdolEngine.generate(_:back:)`, `idol generate --back dos.png`: a second generation from a picture taken from behind (half a turn, same framing; it may come from an image model) is registered on the first and fused into the splat, each keeping the half it saw. A tail or folded wings now stick out in profile, in every output (.ply, viewer, USDZ, GLB, STL). `IdolResult.fusion` (`SplatFusionReport`: overlap, outline mismatch at the seam, `isReliable`) says how well they matched; when they do not, the front is kept alone. For existing splats: `SplatFusion.fuse`, `IdolResult.fused(withBack:)`, `idol fuse`, and in Idol Studio "Rebuild the shape of the back". Costs one more generation, about 1 s for the fusion. Checked on one real object so far (a ceramic owl) and on synthetic ones; a slight change of shade can stay visible at the seam.
- **Cleaner meshes by default (USDZ, GLB, STL, quads): every exported shape changes slightly.** On 8 test objects: no self-intersection and no degenerate face left in any STL, light USDZ or quad mesh.
  - The invented back is smooth: the density is averaged where the splat is only haze, before the surface is taken (`confidenceSmoothing`, now also in `PrintOptions`; 0 = off). The owl's STL goes from 9 tunnels and a grainy back to none.
  - Bumps go, edges stay: an edge-aware filter on the normals (`edgeAwareSmoothing`, `--edge-aware-smoothing`, 0 = off).
  - A local repair untangles crossing and folded faces.
  - STL: parts joined to the body only by haze are no longer dropped as floaters (the front of the tin robot was missing).
  - Quads: more regular (81-90 % valence 4, was 78-86 %).
- **`PrintOptions.gridCells` counts cells over the longest side**, no longer over the height: a flat object got a huge grid (avocado: 22 s and 241 tunnels before, 2-4 s and none now).
- **Fixed: `SplatEntity` failed on some splats** (`invalid(bufferCapacity:)`) when the number of Gaussians gave a buffer that was not a multiple of 16 bytes.

## 0.4.0 — 2026-12-13

- **mlx-swift `0.31.6..<0.34.0`**: host apps can move to mlx-swift 0.33 (0.33.0 and 0.33.1); `Package.resolved` follows 0.33.0, where the real-weight suite was run (see the note below on the 50-step trajectory).
- **Light textured USDZ by default.** `writeUSDZ` / `idol export --usdz` write ~20k triangles with a 2048² colour map baked from the Gaussians and a tangent-space normal map from the dense surface (`--lowpoly N`, `--texture-size`, `--no-normal-map`; `--lowpoly 0` / `lowPoly: nil` = the dense mesh as before). GLB and OBJ get the same light mesh on request. Passes `usdchecker --arkit`.
- **Animation mesh** (`--quads N`): all quads (≈ 80-85 % valence 4), closed, textured; USDZ and OBJ keep the quads.
- **Mesh tools**: BVH, quality audit (`idol mesh-audit`, `--audit`), real height in metres (`--height-m`), STL `--keep-gaps`.
- **The invented back looks right.** With a single picture, the back of the splat is a faint haze around a dark core; the export now composes it as a viewer does (colour seen from outside, in the bake and in vertex colours), smooths where the splat is only haze (`--haze-smoothing`, 0 = off), and takes a material roughness (`--roughness`).
- **Back view, colour only** (`--back-view img`, `ViewProjection`): a picture of the object's back (for example made image-to-image from the input picture) is registered on the mesh silhouette seen from the input camera turned half a turn (camera first refined on the input picture), colour-matched to the seen sides, and blended where the splat is only haze. The shape of the back is unchanged: a tail painted on the back does not stick out in profile; that is the work in progress (`tasks/T-8.8.md`). Without the option, outputs are byte-identical.
- **Optional AB2 integrator** for the sampler (`FlowSampler.Integrator`); Euler stays the default, bit-identical.

Note on mlx-swift 0.33 (carried over from the unreleased 0.3.4): validated at 0.33.0 on the real weights: 74 tests, 0 skipped (parity of every network, turbo, `IdolEngine` with cancellation, end-to-end generation with STL), `idol parity decode` (fp32 anchors bit-exact, PLY max |Δ| 1.9e-6), arm64 + x86_64 build of `IdolCore` and `IdolUI`. **Not bit-identical:** the 50-step guided trajectory against PyTorch is the same up to step 25 (relL2 1.317e-4 at step 10 in both versions, 4.45e-4 vs 4.49e-4 at step 25), then drifts further in the last steps — final latent relL2 0.0082 at 0.33.0 vs 0.0031 at 0.31.6 (same tree, A/B; reproducible), camera 0.0015 vs 0.0013, threshold 0.02. A single denoiser forward is unchanged (fp16 equal to 10 digits, fp32 7.68e-5 in both) and turbo stays at 2.24e-3: rounding amplified by 50 guided steps, not a changed operator. A `.quality` generation with the same seed no longer gives the same object; turbo is unaffected within its parity.

Also since 0.3.3:

- **Sharper meshes (USDZ, GLB) — not puffy any more.** The mesh was the iso-surface of a point-sampled, blurred density at 4 % of its peak: it sat in the Gaussians' tails, 2-3 cells outside the object. Now every Gaussian is an exact extinction kernel and the surface is where a ray loses half its light, as in a render; the solid is what a viewer above or level with the object cannot see, so open tops stay open (the foosball's rods and players are back) and the never-seen underside does not empty the inside. 60 Taubin passes remove the voxel steps. The USDZ also halves in size (29 → 13 MB on the foosball). `MeshExtractionOptions.isoFraction` is ignored (deprecated); `minimumOpacity` defaults to 0.
- **Printable STL** (`IdolResult.writeSTL`, `PrintPreparation`, `idol export --stl`, `idol generate --stl`, Idol Studio's Export menu): the same solid, then minimum thickness, flat base or convex-hull plinth, ambiguity repair, surface nets, smoothing, quadric decimation. Watertight and manifold by construction and checked (`PrintReport`). Fox, foosball, avocado, backpack: one shell each, watertight, manifold, 3-8 s. No Blender, no new dependency.

## 0.3.3 — 2026-11-16

- **Cancellation in `.quality` waits half a step instead of a whole one.** The guided step evaluates its conditional forward on its own and checks cancellation before the negative forward. Bit-identical: same PLY bytes for a 6-step guided generation, same 50-step parity against PyTorch (final latent relL2 0.0030875097, unchanged). Cost: one graph build (13.7 ms) per step; interleaved in one process, 12 steps each, median 11.96 s before vs 11.99 s after, within noise. The engine test bounds the latency by 0.6 × the measured step (5.1 s for a 10.1 s step).

## 0.3.2 — 2026-11-16

- **`IdolEngine` gives its thread back.** `MLXThread`'s loop never returned, so every dropped engine left one parked thread (16 MB of stack reserved) — one per release/reload cycle in an app that frees the engine between objects (reported by Fluxforge Studio). New `MLXThread.stop()` (drains the queued jobs, then the thread exits; `run` throws `CancellationError` and `async` returns `false` afterwards) and `isFinished`; `IdolEngine.deinit` calls `stop()`. Checked on the real weights: 3 load/release cycles leaked 3 threads before (14 → 17), none after (10 → 10).
- **Cancellation latency, documented correctly**: the check sits between denoising steps, so the bound is one step — ≈ 0.2 s in turbo, one guided step (≈ 10-15 s, two full forwards) in `.quality`. The 0.7 s quoted for 0.3.0 was a cancel that landed during the encoders. The engine test now cancels mid-denoising and bounds the latency by the measured step.

## 0.3.1 — 2026-11-15

- **mlx-swift `0.31.6..<0.33.0`** instead of `exact: "0.32.3"`, so that apps pinning 0.31.6 (Fluxforge Studio with flux-2-swift-mlx and yue2-mlx-swift) can resolve the package. Validated at 0.31.6 on the real weights: 62 tests (parity of every network, turbo, `IdolEngine` with cancellation), `idol parity decode|denoise` (fp32 anchors bit-exact, 50-step latent 3.1e-3), an end-to-end generation with USDZ (`usdchecker --arkit` passes). The upper end (0.32.3) is the v0.3.0 validation. No code change.

## 0.3.0 — 2026-11-15 — public release

- **Whole pipeline in Swift/MLX**, checked against the Python SDK on real weights: BiRefNet (Swin-L, deformable convolution), DINOv3 ViT-H+/16, FLUX.2 VAE encoder, denoiser (50 steps CFG or idol-turbo 5 steps), octree + Gaussian decoders.
- **API**: `IdolEngine` (async, cancellable, own MLX thread), `IdolModels` (status, resumable verified downloads, gated repos via `hf auth login`), `IdolSettings` (`.turbo`, `.quality`), `IdolResult` (PLY, USDZ, GLB).
- **IdolUI**: `SplatEntity`, `SplatView` (RealityKit 27 Gaussian splats), `SplatRenderer` (offscreen).
- **Exports**: USDZ (texture atlas, UsdPreviewSurface, passes `usdchecker --arkit`) and GLB (vertex colours) from any splat.
- **Idol Studio**: the Space on the Mac (settings, examples, viewer, export).
- Performance: fused rotary + RMSNorm (−4 %, bit-exact), bounded MLX cache (process peak 34 → 11 GB).

## 0.1.0 — 2026-11-15

- Package `SperidSwift`: `SperidCore` (pinned `HubFile`s, models directory, safetensors header reader, `WeightContract`), `IdolCore`, CLI `idol`, mlx-swift 0.32.3 pinned exact.
- `IdolCore`: `IdolConfig` (the published `config.json`), `IdolRequest` (SDK defaults and bounds, `.turbo`), `IdolWeights` (every file pinned to a Hub revision with its SHA-256, tensor-count and anchor-shape contracts from the published headers), `FlowSchedule` (Euler grid, network time, turbo phase), `NoiseSource` (every random draw injectable), `SystematicSampler` (octree resampling, CPU), `GaussianCloud` (activations), `PLYWriter` (standard 3DGS PLY, z-up → y-up), `CameraPose`.
- CLI: `idol info` (local copies vs contracts, headers only), `idol schedule`.
- Plan rév. 1 (`PLAN.md`, `plan/`), cards for Jalon 1 (`tasks/`), knowledge base (`docs/knowledge/`).

## Unreleased — Jalon 1 (2026-11-15)

- `HubDownloader` (resume, SHA-256, gated-repository error) and `idol download [--turbo]`.
- Decoder layers (`LayerNorm32`, `MultiHeadRMSNorm`, sinusoidal and point embedders, attention, both cross blocks), `OctreeDecoder` + CPU `OctreeDescent`, `GaussianDecoder` + `GaussianAssembly`, `IdolDecoder`; `ReplayNoise` / `SeededNoise`.
- `idol decode`, `idol parity decode`; tiny fixtures from the upstream classes, real fixtures without the gated encoders (unconditional latent from the real denoiser).
- Parity: fp32 anchors bit-exact, Gaussian decoder 5e-6 (fp32), PLY 1.9e-6 from `save_ply`.
