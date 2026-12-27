# Weights and licences

Nothing is committed: files are downloaded into `$SPERID_MODELS_DIR/<repo id>/<path>` (default `~/Library/Caches/models`) and checked against the revision and SHA-256 pinned in `IdolWeights` (Hub tree API, 2026-11-15).

| File | Size | Precision stored | Licence | Gated |
|---|---:|---|---|---|
| `speridlabs/idol` `denoiser.safetensors` | 1.48 GB | F32 | Apache-2.0 | no |
| `speridlabs/idol` `decoder.safetensors` (octree) | 0.20 GB | F32 | Apache-2.0 | no |
| `speridlabs/idol` `decoder_gs.safetensors` | 0.95 GB | F32 | Apache-2.0 | no |
| `speridlabs/idol` `birefnet.safetensors` | 0.44 GB | F16 | Apache-2.0 | no |
| `speridlabs/idol-turbo` `idol_turbo_lora.safetensors` (v5) | 0.12 GB | F32 | Apache-2.0 | no |
| `facebook/dinov3-vith16plus-pretrain-lvd1689m` `model.safetensors` (rev. `c807c9e`) | 3.36 GB | F32 | DINOv3 licence (Meta) | **yes** |
| `black-forest-labs/FLUX.2-small-decoder` `full_encoder_small_decoder.safetensors` (rev. `a3efc24`, encoder used) | 0.25 GB | F32 | Apache-2.0 | no |
| `Comfy-Org/Idol` `clip_vision/dino_v3_vit_h_bf16.safetensors` | 1.68 GB | BF16 | labelled Apache-2.0 by the repack | no |
| `Comfy-Org/Idol` `vae/flux2-vae.safetensors` | 0.34 GB | F32 | labelled Apache-2.0 by the repack | no |

The publishers' own repositories are the default (`idol download`, `IdolModels.download`); only DINOv3 is gated, its token comes from `HF_TOKEN` or `hf auth login`. The VAE encoder is bit for bit the one of the non-commercial `FLUX.2-dev`, which the SDK reads. The Comfy repack is listed for reference only and is not used ([decisions/weights-source](knowledge/decisions/weights-source.md)). `idol info` reports, for each file, `absent`, `present`, `ok` (contract verified) or `MISMATCH`.

Contracts (tensor counts read from the published headers): denoiser 560, octree decoder 60, Gaussian decoder 328, BiRefNet 742, turbo LoRA 448, DINOv3 615, FLUX.2 VAE 251. Rerun `python3 -I Scripts/reference/dump_headers.py` after any revision bump.

Prequantized packs (8-bit, SHA-256 sidecars, `VincentGOURBIN/idol-mlx-packs`) are planned for Jalon 6 and published only after approval.
