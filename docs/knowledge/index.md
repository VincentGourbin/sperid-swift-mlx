---
okf_version: "0.1"
---

# Base de connaissances — sperid-swift-mlx

Journal d'ingénierie du portage (bundle OKF). `log.md` porte l'historique horodaté ; les
sous-répertoires accumulent les conclusions durables.

## Benchmarks
Mesures reproductibles (état des horloges GPU, écart ±2 %).
- [Profil M3 Max du pipeline Swift](benchmarks/m3max-profile-2026-11-15.md) — turbo 22 s (débruitage 77 %, GPU 100 %, aucun goulot CPU) ; bloc joint : SDPA 59 % ; fusion rotation+RMSNorm −4 % exacte ; cache 2 Go : pic process 34 → 11 Go ; pic MLX 11 Go = convolution pleine résolution du VAE (im2col).

## Decisions
- [Source des poids des encodeurs](decisions/weights-source.md) — DINOv3 gated sans accès au 2026-11-15 ; dépôt officiel recommandé, repack Comfy en repli ; VAE FLUX.2 pris dans `FLUX.2-small-decoder` (Apache-2.0), identique à FLUX.2-dev.
- [Organisation du paquet](decisions/package-layout.md) — `SperidCore` partagé + `IdolCore` + `idol` ; copie depuis les dépôts frères, pas de dépendance ; octree sur CPU ; bruit injectable.
- [Formats de sortie](decisions/output-formats.md) — PLY fait (Blender 5.3 l'importe) ; RealityKit 27 rend les splats nativement (vérifié SDK) ; USD 26.03 splats sans Quick Look ; USDZ universel = maillage à extraire.
- [Profils de référence (prévus)](decisions/reference-profiles.md) — matrice `<bits>bit-fast|lean` + famille `turbo/`, tout « à mesurer ».

## Pitfalls
Numérotés comme `plan/11-pieges.md`.
- [Plantage MLX entre threads dans l'app](pitfalls/mlx-cross-thread-app-crash.md) — poids paresseux chargés sur un thread, évalués sur un autre ; tout matérialiser au chargement, un seul thread MLX (`MLXWorker`).
- [La surface d'un splat est sa transmittance](pitfalls/splat-is-a-shell-not-a-solid.md) — iso sur densité floutée = objets bouffis ; vote de rayons = bacs remplis ; solide = ce qu'on ne voit pas d'en haut ni de côté à T 0,5.
- [Le dos d'un splat en vue unique est une brume](pitfalls/haze-back-of-single-view-splat.md) — opacité 0,02-0,08 au dos contre 0,8 en face : couleur vue de l'extérieur, lissage selon la confiance.
- [Carte de normales PNG marquée sRGB](pitfalls/normal-map-png-srgb.md) — taches qui suivent les îlots UV : la carte lue en sRGB par Blender ; l'écrire en PNG linéaire (la base tangente était juste).
- [PLY 3DGS y-bas](pitfalls/ply-y-down-convention.md) — `save_ply` écrit (x, −z, y) : le haut de l'objet sur −y ; RealityKit (y-haut) le tourne d'un demi-tour (n° 21).
- [`Float.pi` arrondi vers zéro](pitfalls/swift-float-pi-rounded-toward-zero.md) — un ulp sous le π de torch, 2,4e-4 sur sin/cos à 3000 rad ; `Float(Double.pi)` ; l'`exp` de torch à ~1 ulp impose une tolérance trig de 3e-4 (n° 20).

## Investigations
- [Maillages utilisables (USDZ/AR, STL)](investigations/maillages-utilisables.md) — pratiques établies de décimation, UV, cuisson, impression contre notre `Export/` ; écart majeur : AR à 120-330 k sans UV ni normal map ; risque : l'épaisseur 1,2 mm colle les doigts ; 6 fiches candidates.

## Transmissions et mémoire
- [Mémoire d'agent](agent-memory.md) — conventions de Vincent, état du projet : à lire en début de session.
