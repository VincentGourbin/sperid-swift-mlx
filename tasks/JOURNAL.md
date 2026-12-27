# Journal d'exécution

Une entrée par fiche, en fin de fichier (gabarit dans `AGENTS.md` §6).

## T-1.0 — Squelette du paquet, scripts, CLAUDE.md, sortie et contrats — 2026-11-15 — validée
- Fait : `Package.swift` (SperidCore, IdolCore, `idol`, SperidTests ; mlx-swift 0.32.3 exact) ; `SperidCore/{SperidError,Loading/{HubFile,ModelsDirectory,SafetensorsHeader,WeightContract}}` ; `IdolCore/{Configuration/{IdolConfig,IdolRequest,IdolWeights},Sampling/{FlowSchedule,NoiseSource},Decoding/SystematicSampler,Output/{GaussianCloud,PLYWriter,CameraPose}}` ; CLI `idol info|schedule` ; `Scripts/{check-build,check-tests,run-tests,link-references,plan-concat}.sh`, `Scripts/reference/dump_headers.py` ; plan rév. 1, docs, base OKF.
- Bug réel rencontré : `SystematicSampler` — la référence divise par `clamp_min(sum, 1)` (une ligne de somme < 1 n'est pas renormalisée) et `1 − 1e-12` vaut 1 en fp32 ; première version fausse, corrigée avant les tests. `searchsorted(side='left')` envoie une valeur sur une frontière dans le bac de gauche (test `[3, 2, 2, 1]`).
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh` → `TESTS OK (19 tests, 0 skippés)`
- Limites connues : aucun modèle ; `GaussianCloud.activate` est la référence CPU de l'activation MLX à venir (T-1.6) ; contrats vérifiés sur les en-têtes publiés seulement (aucun poids local).
- Pas d'agent : 0 · appels d'outils : ~60 (session de conception)

## T-1.1 — Environnement Python de référence — 2026-11-15 — validée
- Fait : `Scripts/reference/setup_venv.sh` (uv, Python 3.12, idol-sdk editable, torch 2.15.0, MPS disponible), `Scripts/reference/run_sdk.py` (une image → `.ply`, `_input.png`, `_camera.json`).
- Bug réel rencontré : aucun.
- Validation : `.venv-ref/bin/python -I -c "import idol; print('IDOL OK')"` → `IDOL OK`
- Limites connues : passe SDK complète reportée à l'accès DINOv3 (`auth_check` → `GatedRepoError` le 2026-11-15) ; FLUX.2-dev accessible. Le Jalon 1 n'en dépend pas.
- Pas d'agent : 0 · appels d'outils : 4

## T-1.2 — Téléchargement des poids et `idol download` — 2026-11-15 — validée
- Fait : `SperidCore/Loading/{HubDownloader,ChunkedDownloadDelegate}.swift` (copie adaptée de YuE2 `ModelDownloader` : `[HubFile]`, `.part` + Range, SHA-256 épinglé, fichier présent et vérifié sauté, 401/403 ⇒ `gatedRepository`), `IdolCLI/DownloadCommand.swift` (`idol download [--turbo]`), CLI passé en `AsyncParsableCommand` ; `Tests/SperidTests/HubDownloaderTests.swift` (serveur `URLProtocol` factice).
- Bug réel rencontré : aucun.
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh HubDownloaderTests` → `TESTS OK (4 tests, 0 skippés)` ; `idol info` → `ok` sur denoiser, decoder, decoder_gs, birefnet (et idol_turbo_lora)
- Limites connues : durée non relevée (quelques minutes, 3,2 Go) ; DINOv3 et VAE pas encore téléchargeables par `idol download` (Jalon 3).
- Pas d'agent : 0 · appels d'outils : 5

## T-1.3 — Fixtures tiny, `check-fixtures.sh`, `check-parity.sh` — 2026-11-15 — validée
- Fait : `Scripts/reference/{_common,tiny_fixtures}.py` (classes amont, C 64, 4 têtes × 16, ctx 16, fp32 forcé via `module.dtype`), `parity/tiny_layers.safetensors` (193 tenseurs : normes, RMSNorm, FFN, pos v2, plongements temps/niveau, attention self/cross, deux blocs, décodeur octree + descente complète 256 points / 4 niveaux, décodeur gaussien + `to_representation`), `Scripts/check-fixtures.sh`, `Scripts/check-parity.sh`.
- Bug réel rencontré : les décodeurs amont forcent fp16 par `self.dtype` (et `convert_module_to_f16`) même sur CPU — remis en fp32 pour le tier 1. Tirages de `systematic_sample` groupés par `counts.unique(sorted=False)` : l'enregistreur recalcule les groupes et sert `torch.rand` depuis une table par cellule (fonction amont inchangée), d'où des offsets rejouables dans l'ordre des cellules.
- Validation : `.venv-ref/bin/python -I Scripts/reference/tiny_fixtures.py` → `wrote …/parity/tiny_layers.safetensors (193 tensors, 2168870 bytes)` ; `Scripts/check-fixtures.sh` → `FIXTURES OK`
- Limites connues : fichier 2,17 Mo (seuil indicatif de la fiche 2 Mo, accepté) ; descente tiny à 4 niveaux (real : 8).
- Pas d'agent : 0 · appels d'outils : 4

## T-1.4 — Couches communes Swift et parité tiny — 2026-11-15 — validée
- Fait : `Sources/IdolCore/Models/Layers/{Norms,Embedders,Attention,CrossBlocks,ModuleLoading}.swift` (LayerNorm32 à eps paramétré, MultiHeadRMSNorm L2, SinusoidalEmbedder, PcdPositionEmbedderV2, FeedForwardNet GELU tanh, MultiHeadAttention self/cross, ModulatedCrossOnlyBlock, TransformerCrossBlock, chargement strict `verify: .all`) ; `Tests/SperidTests/{TinyParity,TinyLayersParityTests}.swift`.
- Bug réel rencontré : `Float.pi` de Swift arrondi vers zéro (piège 20, `docs/knowledge/pitfalls/swift-float-pi-rounded-toward-zero.md`) ; `args * 2 * π` en deux arrondis ; fréquences v2 : `torch.linspace` = FMA par moitié ; générateur : `randomize` écrasait les buffers non persistants (corrigé, fixtures régénérées).
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh TinyLayersParityTests` → `TESTS OK (7 tests, 0 skippés)` (rel < 1e-5, trig grands angles < 3e-4) ; `Scripts/check-fixtures.sh` → `FIXTURES OK`
- Limites connues : tolérance trig 3e-4 (l'`exp` fp32 de torch n'est pas correctement arrondi).
- Pas d'agent : 0 · appels d'outils : 12

## T-1.5 — Décodeur octree et descente (bruit rejoué) — 2026-11-15 — validée
- Fait : `Models/Decoders/OctreeDecoder.swift`, `Decoding/OctreeDescent.swift` (CPU, probabilités par closure), `Sampling/ReplayNoise.swift` (+ `SeededNoise`), `Models/Layers/SinusoidalTables.swift` (généré par `Scripts/reference/dump_sinusoid_tables.py`), `ModuleLoading.referencePrecision` (Linear des blocs en fp16, normes et reste en fp32), `Scripts/reference/real_fixtures.py` (latent réel par la branche **non conditionnée** du vrai débruiteur, sans encodeur ; descente fp16 sur MPS + descente fp32 CPU, tirages et cellules par niveau enregistrés), `Tests/SperidTests/{TinyOctreeParityTests,RealDecoderParityTests}.swift`.
- Bug réel rencontré : (1) en fp16 une différence de probabilité de 1e-4 fait passer un point dans la cellule voisine dès le niveau 2 (49 cellules au lieu de 48) : la comparaison au bit n'existe qu'en fp32, le fp16 se juge par recouvrement d'occupation ; (2) **fixture** : les constructeurs amont passent les blocs en fp16 avant `load_state_dict`, un `.float()` après coup donnait une « référence fp32 » aux poids arrondis fp16 (écart 3e-3 → 4e-5 une fois corrigé) ; (3) `ReplayNoise` ne tue plus le process sur un compte différent, il le signale.
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh TinyOctreeParityTests` → `TESTS OK (3 tests, 0 skippés)` ; `Scripts/check-tests.sh RealDecoderParityTests` → `TESTS OK (3 tests, 0 skippés)` avec `REALOCTREE fp32 cells [8, 49, 213, 910, 3489, 7336, 8132, 8181] exact true leafOverlap 1.0 mismatches []`, `fp32 max |Δp| ≤ 3.9e-5`, `fp16 max |Δp| ≤ 5.3e-3`, `fp16 overlap16 0.978 overlap32 0.907`
- Limites connues : la porte « au bit » vaut en fp32 ; en fp16 (précision de référence) porte statistique (recouvrement 16³ ≥ 0,97). Débruiteur PyTorch MPS : 358 s pour 50 évaluations (7,2 s chacune), repère non MLX.
- Pas d'agent : 0 · appels d'outils : 12

## T-1.6 — Décodeur gaussien et `to_representation` — 2026-11-15 — validée
- Fait : `Models/Decoders/GaussianDecoder.swift` (16 blocs, buffers `points_offset_perturbation`/`base_offset_scale` chargés), `Decoding/GaussianAssembly.swift` (découpe par attribut, offsets, `lr`, activations en MLX, constantes de biais en fp32 comme torch), `GaussianCloud.activate` aligné sur les mêmes constantes ; `Tests/SperidTests/TinyGaussianParityTests.swift` ; trois tests real ; fixture fp32 du décodeur gaussien (CPU, 97 s).
- Bug réel rencontré : aucun dans le port ; **porte de la fiche mal calibrée** — rel L2 ≤ 1e-3 en fp16 est sous le bruit du fp16 de la référence elle-même (Python MPS fp16 à 1,8e-2 de son fp32). Portes recalibrées (voir la fiche).
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh TinyGaussianParityTests` → `TESTS OK (1 tests, 0 skippés)` ; `Scripts/check-tests.sh RealDecoderParityTests` → `TESTS OK (6 tests, 0 skippés)` avec `REALGAUSS fp32 relL2 4.96964e-06`, `REALGAUSS fp16 vs fp32: swift 0.003381391 python 0.01822612`, `REALGAUSS assembly worst relMax 1.1920964e-07`
- Limites connues : temps du forward à 8 192 / 32 768 ancrages non profilé (à faire avec le protocole de mesure, pas en test) ; 1 M de Gaussiennes non essayé.
- Pas d'agent : 0 · appels d'outils : 6

## T-1.7 — `idol decode` : latent → `.ply` ⛔ G-1 — 2026-11-15 — validée (GATE G-1 posée)
- Fait : `Decoding/IdolDecoder.swift` (les deux décodeurs chargés après vérification des contrats, `decode(latent:numGaussians:noise:)`), `IdolCLI/{DecodeCommand,ParityCommand}.swift` (`idol decode`, `idol parity decode`), `Scripts/reference/compare_ply.py`, `Scripts/check-parity.sh` (étape PLY côté Python pour `decode`).
- Bug réel rencontré : aucun.
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-parity.sh decode` → `PARITY OK decode.anchors.fp32 exact=true cells=[8, 49, 213, 910, 3489, 7336, 8132, 8181]`, `PARITY OK decode.gaussian.fp32 relL2=4.96964e-06`, `PARITY OK decode (fp32 anchors exact, Gaussian fp32 relL2 4.96964e-06)`, `PARITY OK decode.ply PLY OK 262144 vertices, max |Δ| 1.91e-06 (tol 1e-05)` ; `idol decode` → `DECODE OK 262144 Gaussians … 10.1 s` (chargement compris, pas une mesure)
- Limites connues : le latent vient de la branche non conditionnée (pas d'image) ; la passe SDK complète sur l'avocat (DINOv3 désormais accessible) tourne encore et n'enregistre pas son latent.
- Pas d'agent : 0 · appels d'outils : 5

## T-2.1 · T-2.2 · T-2.3 — Couches du débruiteur (plongements v1, RePo + rotation entrelacée, attention RoPE, bloc unifié) — 2026-11-15 — validées
- Fait : `Models/Layers/Embedders.swift` (`PcdPositionEmbedderV1`), `Models/Denoiser/{RePo,UnifiedBlock,Denoiser,DenoiserLoading}.swift` (`RePo3DRotaryEmbedding` avec `clamp_mul` écrit comme la référence, `applyInterleavedRotary`, `RopeMultiHeadAttention` RoPE **avant** les normes, `UnifiedTransformerBlock` modulé / non modulé, `IdolDenoiser` complet, `FeedForwardStack`) ; `referencePrecision` restreint aux poids/biais des Linear (les `shift_table` des blocs restent fp32) ; fixture `parity/tiny_denoiser.safetensors` (211 tenseurs, modèle tiny C 128 × 2 têtes × 64) ; `Tests/SperidTests/TinyDenoiserParityTests.swift`.
- Bug réel rencontré : amont — `MLP(mlp_layer_num=1)` est mal formé (`Linear(inner, out)` sur une entrée de 5 canaux) ; le vrai modèle a 2 raffineurs, la fixture aussi.
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh TinyDenoiserParityTests` → `TESTS OK (6 tests, 0 skippés)` (`TINYDIT latent 6.177498e-07 camera 5.804212e-07`) ; `Scripts/check-fixtures.sh` → `FIXTURES OK`
- Limites connues : chemin complexe (`real_valued = False`, MPS) non porté — la forme réelle (cos, sin) est la même rotation.
- Pas d'agent : 0 · appels d'outils : 6

## T-2.4 — `LatentSeqMMFlowModel` réel + chargeur (560 tenseurs) — 2026-11-15 — validée
- Fait : `IdolDenoiser.load` (contrat vérifié, Linear des `blocks`/`noise_refiner`/`context_refiner` en fp16, reste fp32) ; `Scripts/reference/denoiser_fixtures.py` (**objet réel** : avocat de la galerie, prétraitement + DINOv3 + VAE du SDK, bruit graine 0, forward t = 1000 en fp16 MPS et fp32 CPU sur les deux branches, trajectoire 50 pas CFG 3 avec points de contrôle par hook, `.ply` décodé par le SDK) ; `Tests/SperidTests/RealDenoiserParityTests.swift`.
- Bug réel rencontré : aucun dans le port. Seuil fp32 initial (1e-4) trop serré : 30 blocs sur 12 294 jetons, ordre de sommation CPU torch ≠ GPU MLX → 7,7e-5 (cond) et 2,6e-4 (neg) ; seuil 5e-4, quatre fois sous le bruit fp16.
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh RealDenoiserParityTests` → `TESTS OK (2 tests, 0 skippés)` avec `REALDIT fp32 cond latent 7.684536e-05 camera 1.1688283e-05`, `REALDIT fp32 neg latent 0.00025806317 camera 2.7549675e-05`, `REALDIT fp16 cond vs fp32: swift 0.0011472855 python 0.0011109156`, `REALDIT fp16 neg vs fp32: swift 0.0010723813 python 0.0011968968`
- Limites connues : référence fp16 sur MPS (pas CUDA) ; une seule image.
- Pas d'agent : 0 · appels d'outils : 6

## T-2.6 — Échantillonneur Euler + CFG — 2026-11-15 — validée
- Fait : `Sampling/FlowSampler.swift` (`IdolCondition` + `negative` = zéros avant projections, CFG séquentiel ou batché, annulation avant chaque pas, une synchronisation par pas, observateur de pas) ; `idol parity denoise` (`IdolCLI/ParityDenoise.swift`).
- Bug réel rencontré : aucun.
- Validation : `Scripts/check-parity.sh denoise` → `PARITY OK denoise.final latent relL2=0.0058743255 camera relL2=0.0010423532` ; trajectoire `step 10 relL2=0.00014134933`, `step 25 relL2=0.0005064725`, `step 49 relL2=0.0055004708` ; caméra `swift yaw 1.410 pitch 0.355 fov 0.12 | python yaw 1.409 pitch 0.355 fov 0.12` ; `PARITY OK denoise (final latent relL2 0.0058743255)`
- Limites connues : CFG batché non encore comparé (même formule ; à décider en T-2.5) ; 491 s pour 100 évaluations dans la parité (pas une mesure : voir T-2.5).
- Pas d'agent : 0 · appels d'outils : 2

## T-2.5 — Mesure : un forward L = 12 294, lot 1 et 2 — 2026-11-15 — validée (décision mémoire), temps à remesurer
- Fait : `idol profile denoiser [--batch 1|2] [--runs N]` (`IdolCLI/ProfileCommand.swift`, swift-mlx-profiler, entrées aléatoires aux formes réelles, 1 forward d'échauffement) ; A/B/B/A avec 90 s de refroidissement, GPU libre (pgrep).
- Mesure : lot 1 = 5,76 s (A1) puis 3,36 s (A2) ; lot 2 = 7,21 et 7,03 s, soit 3,61 et 3,52 s par échantillon. Pic MLX 2,06 Go (lot 1) / 2,75 Go (lot 2).
- **Décision (mémoire, robuste)** : l'attention n'est **pas** matérialisée — le lot 2 coûte +0,7 Go, pas les +4,8 Go de scores attendus s'ils l'étaient (`plan/03-budget.md` §3.3). Le CFG batché tient sans risque mémoire, même en profil économe.
- **Temps (fragile)** : A1/A2 diffèrent de 70 %, hors de la dispersion ±2 % du protocole — état des horloges GPU. Le meilleur point (3,36 s ≈ 6,5 TFLOPS effectifs sur 22 TFLOP) est sous la fourchette CALCUL (7-15 TFLOPS) ; batché ≈ séquentiel par échantillon, gain non démontré. Remesure longue (plus de runs, échantillon de contrôle) avant toute conclusion de vitesse.
- Validation : `idol profile denoiser --batch 1|2 --runs 3` → `PROFILE denoiser batch=1 peak_mlx=2.16 GB`, `PROFILE denoiser batch=2 peak_mlx=2.89 GB` (×2 chacun) ; lignes ajoutées à `BENCHMARKS.md`
- Repère : PyTorch MPS 7,2 s par forward (même machine, T-1.5) → MLX 2,1× plus rapide au meilleur point.
- Pas d'agent : 0 · appels d'outils : 3

## T-2.7 — `idol denoise` → latent ; chaîne avec le décodage → `.ply` ⛔ G-2 — 2026-11-15 — validée (GATE G-2 posée)
- Fait : `IdolCLI/DenoiseCommand.swift` (`idol denoise --cond … --out latent.safetensors [--ply x.ply] [--noise …] [--guidance sequential|batched]`) ; `idol parity denoise` écrit l'avocat décodé tout en Swift.
- Bug réel rencontré : aucun.
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-parity.sh denoise` → `PARITY OK denoise (final latent relL2 0.0058743255)` ; `.local-runs/parity/avocado_swift.ply` (262 144 Gaussiennes)
- Limites connues : le conditionnement vient encore de Python (DINOv3 + VAE : Jalon 3).
- Pas d'agent : 0 · appels d'outils : 2

## T-3.1 → T-3.5 — Encodeurs d'image en Swift — 2026-11-15 — validées
- Fait : `Models/Encoders/{DINOv3,FluxVAEEncoder,FluxVAETokens,EncoderWeights}.swift` (DINOv3 ViT-H+/16 : patch conv, CLS + 4 registres, RoPE 2D `rotate_half` sur les patches, layerscale, gated SiLU, layer_norm finale d'Idol ; encodeur VAE FLUX.2 aux clés diffusers, GroupNorm à statistiques fp32, posterior échantillonné avec ε rejoué, patchification 2×2, BN eps 1e-4, 5 lignes de zéros) ; poids lus dans le dossier des modèles puis le cache HF (dépôts officiels gated) ; `Scripts/reference/encoder_fixtures.py` ; `Tests/SperidTests/RealEncoderParityTests.swift`.
- Bug réel rencontré : fixture — `vae32_mean` et `vae32_feature2` n'avaient pas la même entrée (le SDK arrondit et calcule `·2 − 1` en bf16) ; Swift : `moments(sdkInput:)`. GroupNorm MLX en bf16 calcule ses statistiques en bf16 (torch : fp32) → `GroupNorm32`.
- Validation : `Scripts/check-tests.sh RealEncoderParityTests` → `TESTS OK (2 tests, 0 skippés)` avec `REALENC dinov3 float32 vs fp32: relL2 1.785392e-06 cos 1.0`, `REALENC dinov3 bfloat16 vs fp32: relL2 0.011745531 cos 0.99993104 | python bf16 relL2 0.011218815`, `REALENC vae float32 vs fp32: mean 2.070674e-05 logvar 2.0443846e-05 feature2 1.608539e-05`
- Limites connues : VAE en fp32 par défaut (bf16 Swift plus loin du fp32 que le bf16 du SDK) ; DINOv3 en bf16 comme la référence.
- Pas d'agent : 0 · appels d'outils : ~15

## T-4.1, T-4.2, T-4.6 — Prétraitement, détourage Vision, pipeline public ⛔ G-4 — 2026-11-15 — validées (BiRefNet T-4.3-4.5 reportées)
- Fait : `Preprocess/{RGBAImage,BackgroundRemover,ImagePreprocessor}.swift` (côté court, alpha réel ou `VisionBackgroundRemover`, érosion 3×3, carré × marge, Lanczos vImage prémultiplié, composite noir), `Pipeline/IdolPipeline.swift` (`generate(image:request:noise:…)`, progression, annulation, `IdolOutput.write` = mêmes trois fichiers que le SDK), `idol generate` ; `Output/PLYReader.swift` (+ test aller-retour) ; app `Sources/IdolStudio` (réglages et exemples du Space, viewer RealityKit 27, ouverture de `.ply`, rendu hors écran `--render`).
- Bug réel rencontré : convention y-bas du PLY (piège 21) ; `pgrep -f` qui se trouve lui-même dans une boucle d'attente (deux fois).
- Validation : `idol generate --image …/avocado.webp` → `GENERATE OK avocado: 262144 Gaussians — preprocess 0.1 s, encode 3.3 s, denoise 596.0 s, decode 3.1 s` ; image prétraitée vs SDK : écart moyen 0,35/255, IoU 0,984 ; `TESTS OK (1 tests)` PLYRoundTrip ; rendu `RENDER OK` (vue de la caméra prédite = image d'entrée)
- Limites connues : détourage Vision ≠ BiRefNet (images sans alpha) ; IoU 0,984 < 0,99 (bords Lanczos) ; débruitage 10 min (turbo : Jalon 5).
- Pas d'agent : 0 · appels d'outils : ~25

## T-5.1 → T-5.3 — idol-turbo — 2026-11-15 — validées (G-5 : revue visuelle envoyée)
- Fait : `Models/Denoiser/TurboLoRA.swift` (`PhaseLoRALinear` : base + delta fp32 `(x·Aᵀ·Bᵀ)·4`, deux experts commutés par `TurboPhaseState` ; injection dans les 28 blocs via `update(modules:)`), `FlowSampler(turbo:)` (slow si t ≥ 0,5, fast sinon), `IdolPipeline(useTurbo:)` (LoRA injectée si présente, phase nulle = base exacte), `idol generate --turbo`, bascule Turbo dans Idol Studio (par défaut) ; `Scripts/reference/turbo_fixtures.py` (le `turbo.py` officiel) ; `Tests/SperidTests/RealTurboParityTests.swift`.
- Bug réel rencontré : aucun. T-5.2 (fusion par phase contre delta à la volée) : delta à la volée retenu sans mesure comparative (fidèle à la référence, +3 % FLOPs CALCUL) — à mesurer avec les leviers de performance.
- Validation : `Scripts/check-tests.sh RealTurboParityTests` → `TESTS OK (3 tests, 0 skippés)` avec `REALTURBO float32 slow vs fp32: swift 0.00014110006`, `fast 0.00017150278`, `float16 slow 0.0018322907 (python 0.0016136391)`, `fast 0.0036271727 (python 0.0035646113)`, `5-step final latent relL2 0.002539` ; `idol generate --turbo` sur 4 exemples du Space → 18,8-24,7 s de débruitage, ≈ 25-31 s au total par objet.
- Limites connues : temps non mesurés selon le protocole (ordre de grandeur).
- Pas d'agent : 0 · appels d'outils : ~10

## T-4.3 → T-4.5 — BiRefNet (Swin-L, convolution déformable, décodeur) — 2026-11-15 — validées
- Fait : `Models/BiRefNet/{Resample,Swin,BiRefNetBlocks,BiRefNet}.swift` (redimensionnement bilinéaire `align_corners=True`, `deform_conv2d` modulée écrite en MLX — échantillonnage bilinéaire torchvision + un GEMM sur les k² échantillons —, Swin-L à fenêtres décalées et biais relatif, entrée multi-échelle, ASPP déformable, décodeur à portes, `remove_background`), `BiRefNetBackgroundRemover`, **détourage par défaut** (`--remover birefnet|vision`) ; `Scripts/reference/birefnet_fixtures.py` (tiny committé + real) ; `Tests/SperidTests/{TinyBiRefNetOpsTests,RealBiRefNetParityTests}.swift`.
- Bug réel rencontré : les clés numériques d'un `nn.Sequential` (`gdt_convs_4.0`) se chargent en tableau MLX, pas en dictionnaire ; `apply` masqué par `Module.apply`.
- Validation : `TinyBiRefNetOpsTests` → `TESTS OK` (`TINYDEFORM k=1 9.2e-08`, `k=3 2.2e-07`, `k=7 5.0e-07`) ; `RealBiRefNetParityTests` → `TESTS OK (1 tests)` avec `REALBIREF float32 … alpha1024 1.0015049e-06 | uint8 mean |Δ| 0.0026, max 1, IoU(>127) 1.0` et `float16 … alpha1024 0.00018794688 | max 3, IoU 0.99994` ; prétraitement Swift (BiRefNet) vs SDK sur 3 images opaques du Space : IoU 0,993-0,998, écart 0,2-1,7/255 ; `Scripts/check-fixtures.sh` → `FIXTURES OK`
- Limites connues : 1,1 s par image (premier passage 5,6 s) ; Vision reste disponible (pas de poids).
- Pas d'agent : 0 · appels d'outils : ~12

## Hors plan — Export USDZ et GLB (demande de Vincent) — 2026-11-15 — validé
- Fait : `Sources/IdolCore/Export/{SplatMesh,SurfaceNets,GLBWriter,USDZWriter}.swift`, `idol export`, `idol generate --glb --usdz`, menu Export dans Idol Studio, rendu hors écran d'un USDZ (`idol-studio x.usdz --render out.png`), `Tests/SperidTests/ExportTests.swift`.
- Bug réel rencontré : `usdchecker` : `inputs:varname` doit être `string` ; USDZ 66 Mo avec sommets dupliqués → points partagés + UV `faceVarying` (29 Mo) ; écriture parallèle dans un tableau Swift (exclusivité) → pointeurs bruts.
- Validation : `Scripts/check-tests.sh ExportTests` → `TESTS OK (3 tests, 0 skippés)` ; `usdchecker --arkit babyfoot.usdz` → `Success!` ; GLB relu en Python (en-têtes, longueurs, indices) ; rendu RealityKit du USDZ.
- Limites connues : maillage bosselé (grille 192), pas de décimation ; couleurs = cuisson des couleurs moyennes (pas de reflets).
- Pas d'agent : 0 · appels d'outils : ~12

## T-7.1 — BVH, métriques, audit — 2026-12-05 — validée
- Fait : MeshBVH (rayon, point le plus proche, chevauchement), PolyMesh, MeshAudit (dégénérés, aiguilles, auto-intersections, bords, non-manifold, coquilles, valence 4, retournés, écart au dense), idol export --audit, MeshToolsTests
- Validation : `Scripts/check-build.sh` → `BUILD OK` ; `Scripts/check-tests.sh MeshToolsTests` → `TESTS OK (4 tests, 0 skippés)` ; renard : STL 200 k, 0 auto-intersection, 69 aiguilles (0,03 %) ; sac à dos 429 (0,21 %)
- Limites connues : audit de la surface sans référence (le dense est la référence)

## T-7.2 — PolyMesh + bas-poly — 2026-12-05 — validée
- Fait : LowPoly.decimate (quadrique : options opt-in qualité 0,2, 8 passes, valence 3 permise, ancrage 1e-3 ; chemin STL inchangé), idol export --lowpoly N, test sphère-cube
- Validation : `Scripts/check-tests.sh MeshToolsTests` → `TESTS OK (5 tests, 0 skippés)` ; 20 k : p95 0,015/0,017/0,032/0,076 %, max 0,06-0,35 % (renard, avocat, sac, robot) ; exports par défaut identiques (SHA-256)
- Limites connues : robot : 8 retournés, 1 auto-intersection (parties fines) ; sphère latitude-longitude (pôles en éventail) mal décimée — cas absent des surfaces nets

## T-7.3 — Dépliage UV — 2026-12-05 — validée
- Fait : UVAtlas (cartes par cône de normales 60°, bords lissés, coupe des cartes repliées (test exact de recouvrement 2D) ou concaves (remplissage < 0,55), fusion des petites cartes, projection sur le plan moyen) + UVPacking (skyline sur profils réels, 4 rotations, marge 2 texels, échelle par bissection)
- Validation : `Scripts/check-tests.sh MeshToolsTests` → `TESTS OK (6 tests, 0 skippés)` ; 20 k, 2048 : renard 95 cartes 54,3 % 7,5 % 0 recouvrement ; avocat 52 / 61,7 % / 7,0 % / 0 ; sac 173 / 55,5 % / 6,8 % / 0 ; robot 367 / 56,8 % / 14,2 % / 0
- Limites connues : utilisation 54-62 % (porte 60 % atteinte sur l'avocat seul) : remplir les creux des grandes cartes reste à faire

## T-7.4 — Cuisson couleur + normales — 2026-12-05 — validée
- Fait : SplatRayColor (Gaussiennes en grille, composition avant-arrière par rayon, q* de Mahalanobis), TextureBake (texel → point/normale bas-poly, rayon depuis l'extérieur, impact dense refusé s'il fait face ailleurs, normale en espace tangent OpenGL, dilatation 16 anneaux), PolyMesh.computeTangents ; atlas rendu déterministe (dictionnaires triés)
- Validation : `Scripts/check-tests.sh MeshToolsTests` → `TESTS OK (7 tests, 0 skippés)` (aller-retour de la carte de normales sur une sphère bosselée : écart moyen < 5° et < moitié du bas-poly seul) ; renard 2048 : cuisson 11 s, deux passes identiques (SHA)
- Limites connues : cuisson 11 s à 2048 (rayons) ; relief de la carte limité par la grille 192 du dense

## T-7.5 — Écrivains texturés — 2026-12-05 — validée
- Fait : TexturedGLBWriter (TANGENT, TEXCOORD_0, couleur + normal map PNG embarqués), TexturedUSDZWriter (points soudés, faces 3/4, st indexé faceVarying, couleur sRGB + normale raw scale/bias), OBJWriter (quads gardés, MTL map_Kd/map_Bump, couleurs par sommet sans texture), idol export --lowpoly N --texture-size --obj --no-normal-map
- Validation : `Scripts/check-tests.sh MeshToolsTests` → `TESTS OK (8 tests, 0 skippés)` ; `ExportTests` → `TESTS OK (3 tests, 0 skippés)` ; `usdchecker --arkit` → Success ; exports par défaut identiques (SHA-256) ; USDZ 20 k : renard 6,7 Mo (10,4), avocat 7,3 (16,0), sac 8,8 (26,9) ; rendu RealityKit : yeux, truffe, plastron nets (le dense les floute)
- Limites connues : PNG lourds (couleur 3 Mo, normales 2,3 Mo) : JPEG pour la couleur à évaluer

## T-7.6 — Quads pour l'animation — 2026-12-05 — validée
- Fait : QuadRemesh : décimation à quads/2 triangles → champ 4-RoSy (axe vertical projeté, 200 itérations) → appariement des triangles (convexe, pli ≤ 45°, coût équerre + alignement), glouton + chemins augmentants → subdivision tout-quad → projection sur le dense (orientée) + relaxation tangentielle, mouvements qui créent des intersections annulés ; idol export --quads N ; candidat surface nets grossier écarté (valence 4 : 49-60 %) ; plantage corrigé (tranche vide de la cuisson)
- Validation : `Scripts/check-tests.sh MeshToolsTests` → `TESTS OK (9 tests, 0 skippés)` ; 8000 : renard 8204 quads, valence 4 85,3 %, 0 intersection, p95 0,057 % ; sac 83,9 % / 0 / 0,129 % ; avocat 84,6 % / 0 / 0,066 % ; rendu Blender fil de fer propre
- Limites connues : robot (dur, parties fines) : valence 77,5 %, 47 intersections ; boucles d'arêtes régulières mais pas guidées par les membres (pas de courbure ni de symétrie)

## T-7.7 — STL : fentes gardées — 2026-12-05 — validée
- Fait : VoxelSolid.thickenKeepingGaps (parties fines épaissies de r, jamais dans les fentes qu'une fermeture remplirait, élargies de r ; matière ajoutée reliée à la pièce d'origine), PrintOptions.keepGaps, idol export/generate --keep-gaps ; témoin des deux barres à 0,8 mm
- Validation : `Scripts/check-tests.sh PrintMeshTests` → `TESTS OK (9 tests, 0 skippés)` ; slicer-judge sur 9 objets : défaut 1 PASS 8 WARN 0 FAIL → keep-gaps identique fichier par fichier ; exports par défaut identiques (SHA-256)
- Limites connues : pas d'objet à doigts dans le jeu témoin : gain montré sur le seul témoin synthétique ; défaut inchangé (décision G-7)

## T-7.8 — Options d'usage (échelle réelle AR) — 2026-12-05 — validée
- Fait : idol export --height-m h : hauteur réelle en mètres, posé sur y = 0, empreinte centrée (dense et low poly/quads, appliqué après la cuisson) ; docs/CLI.md documente --lowpoly, --quads, --keep-gaps, --height-m, --audit ; LOD = plusieurs --lowpoly N (pas d'option dédiée) ; OBJ couleur par sommet déjà écrit par le chemin dense
- Validation : renard --height-m 0.3 : y ∈ [0 ; 0,300], dense et quads, `usdchecker --arkit` Success ; `Scripts/check-tests.sh` → `TESTS OK (86 tests, 0 skippés)` ; exports par défaut identiques (SHA-256)
- Limites connues : pas d'OBJ couleur depuis le solide STL (impression couleur) ; pas de LOD empilés dans un même fichier

## T-7.9 — G-7 option B : normales en PNG linéaire, USDZ léger par défaut — 2026-12-05 — validée
- Fait : carte de normales écrite en PNG linéaire (writePNG/pngData linear:, profil ICC linéaire, sans morceau sRGB) — cause des taches de la planche : lue en sRGB par Blender, base tangente juste (0,1° médian vs MikkTSpace) ; ARMesh/ARMeshOptions (IdolCore) ; USDZ par défaut = ~20k triangles, couleur + normales 2048² dans idol export (--lowpoly nil → USDZ léger, GLB/OBJ denses ; --lowpoly 0 → dense d'avant), idol generate, IdolResult.writeUSDZ(lowPoly:), Studio ; piège normal-map-png-srgb ; CLI.md, API.md
- Validation : `Scripts/check-tests.sh` → `TESTS OK (88 tests, 0 skippés)` ; GLB et STL par défaut identiques à la référence (SHA-256), `--lowpoly 0` USDZ identique ; USDZ 6,7 / 7,3 / 8,8 Mo au lieu de ~10 ; `usdchecker --arkit` Success ; rendu RealityKit et Blender sans taches
- Limites connues : export USDZ plus long (+10 à 20 s en Release ; 101 s dans le test Debug, ramené à 2000 triangles / 128²) ; robot : quads toujours sous la cible

## T-8.1 — Couleur vue de l'extérieur (cuisson) — 2026-12-05 — validée
- Fait : SplatRayColor.sample (opacité de pointe) et seen (colonne depuis la surface suivante le long de la normale, ou de loin, jusqu'à 10 % de la diagonale sous la surface) ; rayons coupés à la boîte des gaussiennes, arrêtés une fois opaques ; TextureBake.Options.viewFromOutside (défaut)
- Validation : chouette : tache sombre du dos supprimée (luminance du dos 0,34 → teinte des flancs au rendu) ; cuisson 16-21 s ; test hazeIsSeenFromOutside
- Limites connues : le dos reste ce que le modèle a inventé (pas de vue arrière)

## T-8.2 — Lissage selon la confiance (brume) — 2026-12-05 — validée
- Fait : MeshExtractionOptions.confidenceSmoothing = 200 : passes de Taubin pondérées par l'opacité de pointe locale (1 sous 0,2, 0 au-dessus de 0,6) et par les pics ; idol export --haze-smoothing
- Validation : déplacement face p95 0,000 % de la diagonale, dos p95 0,125 % ; galerie renard/sac/avocat sans régression ; STL identique au bit près
- Limites connues : petites rainures au bord des ailes de la chouette (vraies rainures exagérées ; ni pli ni auto-intersection)

## T-8.3 — Couleur débruitée dans la brume — 2026-12-05 — validée
- Fait : rayons décalés dans le plan tangent quand seule la brume est traversée
- Validation : gros plan du dos avant/après : aucune différence visible ; cuisson 75 s au lieu de 21 s
- Limites connues : non adoptée, code retiré (mesure consignée dans SplatRayColor.seen)

## T-8.4 — Couleurs par sommet vues de l'extérieur — 2026-12-05 — validée
- Fait : MeshExtractionOptions.colorFromOutside (défaut) : SplatRayColor.seen le long de la normale de chaque sommet, BVH du maillage dense pour l'occultation
- Validation : GLB / OBJ / --lowpoly 0 de la chouette : dos de la teinte des flancs ; extraction +2-4 s en Release
- Limites connues : test moteur réel ramené à une grille 64 (Debug lent)

## T-8.5 — Rugosité du matériau — 2026-12-05 — validée
- Fait : --roughness r (défaut 1) dans GLB/USDZ denses et texturés
- Validation : usdchecker --arkit Success ; défaut identique ("1")
- Limites connues : pas d'inférence de la brillance depuis l'image

## T-8.6 — Galerie, défauts, tests ⛔ G-8 — 2026-12-05 — validée
- Fait : rendus RealityKit avant/après (chouette, renard, sac, avocat) ; plan 17 ; piège haze-back-of-single-view-splat
- Validation : `Scripts/check-tests.sh` → `TESTS OK (89 tests, 0 skippés)` ; STL par défaut identiques (SHA-256)
- Limites connues : GATE G-8 posée

## T-8.7 — Vue de dos reprojetée — 2026-12-05 — validée
- Fait : ViewProjection (ExtraView, recalage sur la silhouette, gain de teinte, écrêtage des reflets, mélange selon la brume) ; refineCamera sur l'image d'entrée ; TextureBake.Options.views (normales aplanies dans la brume) ; idol export --back-view/--camera/--input-image
- Validation : chouette : recouvrement 0,92, caméra 78°→85° de lacet, ailes et queue visibles au dos, face inchangée, usdchecker --arkit Success ; sans --back-view sorties identiques au bit près ; test backViewIsRegisteredAndPaintedWhereTheSplatIsHaze ; `TESTS OK (90 tests, 0 skippés)`
- Limites connues : couleur seulement (la forme du dos reste devinée) ; image du dos à fournir (non générée par la CLI) ; pas encore dans l'API IdolResult ni idol-studio

## T-8.8 — Vue de dos : API et Studio (étapes 1-2) — 2026-12-13 — validée
- Fait : writeUSDZ/writeGLB(…backView:) → BackViewReport ; BackView, ARMesh.dense ; CLI via la même fonction ; idol-studio Export ▸ Back view
- Validation : USDZ chouette identique au bit près ; caméra identique opaque/alpha ; suite complète verte
- Limites connues : étape 3 : la silhouette du dos ne contient pas la queue → vue de profil nécessaire

## T-8.8 — Vue de dos : API et Studio (étapes 1-2) — 2026-12-13 — validée
- Fait : writeUSDZ/writeGLB(…backView:) → BackViewReport ; BackView, ARMesh.dense ; CLI via la même fonction ; idol-studio Export ▸ Back view
- Validation : USDZ chouette identique au bit près ; caméra identique opaque/alpha ; TESTS OK (91 tests, 0 skippés)
- Limites connues : étape 3 : la silhouette du dos ne contient pas la queue → vue de profil nécessaire

## T-8.8 — Maillages propres et forme du dos — 2026-12-26 — G-9 levée (étape 4 à finir)
- Fait : HazeField.calmed, EdgeAwareSmoothing, MeshRepair, grille du STL sur le plus grand côté, décimation en deux temps, quads régularisés ; SplatFusion dans l'API, la CLI et idol-studio
- Validation : `BUILD OK` (idol, idol-studio) ; 82 tests verts, 17 sautés (vrais poids : fixtures `parity/` absentes de la machine ; code des réseaux inchangé depuis 0.4.0) ; banc de 8 objets : 0 auto-intersection, 0 face dégénérée ; génération réelle face + dos de la chouette par la CLI et par `IdolEngine.generate(_:back:)` (recouvrement 0,85)
- Limites connues : fusion essayée sur un seul objet réel ; bouton du Studio compilé, non essayé à la main ; genre restant 11-20 (dragon, sac, robot) ; nuance visible au raccord

## VAE FLUX.2 sous Apache-2.0 (demande n° 5 de Fluxforge Studio) — 2026-12-27 — validé
- Fait : `IdolWeights.flux2VAE` = `FLUX.2-small-decoder` (sans gate) ; `FluxVAEKeys` (clés BFL → diffusers) ; contrat du fichier dans `idol info`
- Validation : 110 tenseurs identiques au bit à `FLUX.2-dev` ; génération turbo du renard avec chaque fichier : même SHA-256 du PLY ; téléchargement sans jeton HF OK ; `BUILD OK` ; `TESTS OK (102 tests, 18 skippés)` sans poids ; RealVAESource 1/1, RealEngine 3/3 sur vrais poids
- Limites connues : suites de parité Python non relancées (fixtures `parity/` absentes de la machine). RealEngine en debug a dépassé le délai de 900 s (machine chargée) ; relancé avec `SWIFT_OPTIMIZATION_LEVEL=-O` : 223 s
