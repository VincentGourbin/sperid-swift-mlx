# Décision — source des poids des encodeurs (DINOv3, VAE FLUX.2)

**Contexte** (2026-11-15) : Idol lit deux encodeurs gated, `facebook/dinov3-vith16plus-pretrain-lvd1689m`
et `black-forest-labs/FLUX.2-dev` (sous-dossier `vae`). Le compte HF de Vincent lit FLUX.2-dev mais
**pas** DINOv3.

**Constat**
- `Comfy-Org/Idol` @ `e907d8d` redistribue `clip_vision/dino_v3_vit_h_bf16.safetensors` (615 tenseurs,
  clés au format transformers) et `vae/flux2-vae.safetensors`, sans gate, sous l'étiquette apache-2.0 —
  étiquette qui ne reflète pas la licence DINOv3 de Meta.
- L'encodeur FLUX.2 existe aussi en local (`FLUX.2-small-decoder/full_encoder_small_decoder.safetensors`,
  mêmes 111 clés que le VAE Comfy).

**Décision (G-0, 2026-11-15)** : option A retenue par Vincent — dépôt officiel, accès demandé, en attente d'approbation. Proposition initiale : option C — dépôt officiel par défaut (Vincent demande
l'accès ; les Jalons 1-2 n'en dépendent pas), repack Comfy en repli **explicite** (option CLI), jamais
silencieux. Pour le VAE : `FLUX.2-dev` (accessible) par défaut ; le fichier local sert à vérifier
l'égalité des valeurs (T-3.3).

**Non retenu** : choisir Comfy par défaut sans accord (licence) ; dépendre de `flux-2-swift-mlx` pour
charger le VAE (voir `package-layout.md`).

**Mise à jour 2026-11-15** : accès accordé ; DINOv3 et `FLUX.2-dev/vae` téléchargés dans le cache HF.

**Mise à jour 2026-12-27** (demande n° 5 de Fluxforge Studio) : le VAE vient désormais de
`black-forest-labs/FLUX.2-small-decoder` @ `a3efc24` (Apache-2.0, sans gate) au lieu de `FLUX.2-dev` (non
commercial). Comparaison octet par octet de l'encodeur, de `quant_conv` et de `bn` : 110 tenseurs sur 111
identiques à `FLUX.2-dev` @ `26afe3a` ; le 111e est `bn.num_batches_tracked`, jamais lu. Les clés sont au format
BFL (`FluxVAEKeys` les convertit ; projections d'attention stockées en conv 1×1). Non retenu :
`FLUX.2-klein-4B/vae`, aux clés diffusers mais en BF16 (poids arrondis, 1,7e-3 en L2 relatif).

**Ouvert** : format des clés du dépôt DINOv3 officiel (à relire en T-3.1).
