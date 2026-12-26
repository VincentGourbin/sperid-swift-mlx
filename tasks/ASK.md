# Questions à Vincent

Gabarit dans `AGENTS.md` §6. Une réponse est datée et recopiée sous la question.

## ASK — T-1.0 ⛔ G-0 — 2026-11-15
- Contexte : le squelette est vert (`BUILD OK`, `TESTS OK (19)`). Idol lit DINOv3 ViT-H+/16, dépôt **gated** : ton compte HF n'y a pas accès (`HF_FS_ACCESS_DENIED` le 2026-11-15). FLUX.2-dev t'est accessible. `Comfy-Org/Idol` redistribue DINOv3 (bf16) et le VAE sans gate, sous l'étiquette apache-2.0, ce qui ne correspond pas à la licence DINOv3 de Meta.
- Ce que j'ai essayé : lecture des en-têtes Comfy (615 tenseurs, format transformers) ; le checkpoint local `FLUX.2-small-decoder/full_encoder_small_decoder.safetensors` porte les mêmes 111 clés d'encodeur que le VAE Comfy (valeurs à comparer en T-3.3).
- Question 1 : source de DINOv3 ?
- Options : A) tu demandes l'accès sur https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m (recommandé ; les Jalons 1-2 n'en dépendent pas, l'approbation a le temps d'arriver) ; B) repack `Comfy-Org/Idol` par défaut ; C) A par défaut, B en repli explicite (`--dinov3-source comfy`).
- Question 2 : nom du dépôt / paquet / CLI : `sperid-swift-mlx` / `SperidSwift` / `idol` — on garde ?
- Question 3 (non bloquante) : détourage au Jalon 4 — BiRefNet porté (fidèle, coûteux : Swin-L + conv déformable) ou Vision d'Apple par défaut et BiRefNet en option ?

### Réponses de Vincent — 2026-11-15
- Question 1 : **A** — accès demandé sur `facebook/dinov3-vith16plus-pretrain-lvd1689m` (en attente d'approbation). Pas de repack Comfy par défaut.
- Question 2 : **nom gardé** — `sperid-swift-mlx` / `SperidSwift` / `idol`.
- Question 3 : ouverte (à trancher avant le Jalon 4).

## ASK — T-1.7 ⛔ G-1 — 2026-11-15
- Contexte : Jalon 1 terminé. La moitié aval du pipeline (latent → octree → Gaussiennes → `.ply`) est en Swift : en fp32, ancrages identiques au bit à Python et décodeur gaussien à 5e-6 ; en fp16 (précision de référence), Swift est 5× plus proche du fp32 que PyTorch MPS ; le `.ply` écrit est à 1,9e-6 de `save_ply`.
- Ce que j'ai essayé : faute d'image encodée au moment des fixtures, le latent vient du **vrai débruiteur sur la branche non conditionnée** (condition nulle) : un objet « moyen », pas un objet d'une photo.
- Question : ouvres-tu les deux fichiers dans un viewer 3DGS (SuperSplat, https://superspl.at/editor, glisser-déposer) et confirmes-tu qu'ils montrent le même objet ?
  - Python : `~/Library/Caches/models/parity/uncond.ply`
  - Swift : `.local-runs/parity/decode_swift_fp16.ply` (dans le dépôt)
- Options : A) même objet, on passe au Jalon 2 (débruiteur) ; B) différence visible (décrire).
- Rappel, non bloquant : Q3 de G-0 (détourage BiRefNet ou Vision d'Apple) reste ouverte pour le Jalon 4.

### Réponse de Vincent — 2026-11-15
- G-1 : **A** — même objet. On passe au Jalon 2, **avec de vrais objets** désormais : les fixtures du débruiteur et des étapes suivantes partent d'images de la galerie (DINOv3 accessible), plus de latent non conditionné.

## ASK — T-2.7 ⛔ G-2 — 2026-11-15
- Contexte : Jalon 2 terminé sur un **objet réel** (l'avocat de la galerie). Conditionnement réel calculé par Python (DINOv3 + VAE), puis tout le reste en Swift : 50 pas CFG 3 → latent final à 5,9e-3 de Python, caméra identique → octree → Gaussiennes → `.ply`.
- Question : l'avocat Swift et l'avocat Python sont-ils le même objet dans le viewer ?
  - Python : `~/Library/Caches/models/parity/avocado_fixture.ply` (même bruit de départ que Swift) ; image vue par le modèle : `.local-runs/sdk/avocado_input.png`
  - Swift : `.local-runs/parity/avocado_swift.ply`
- Options : A) même objet → Jalon 3 (encodeurs DINOv3 + VAE en Swift, puis l'image entière en Swift) ; B) différence visible (décrire).
- Point de mesure (T-2.5) : pas de risque mémoire (attention fusionnée) ; temps par évaluation 3,4-5,8 s selon l'état du GPU, à remesurer proprement avant d'optimiser.

### Réponse de Vincent — 2026-11-15
- G-2 : **A** (« ça a l'air pas mal du tout ») ; cible de qualité = le Space `speridlabs/idol` (même code que la référence, vérifié). Question nouvelle : sorties USDZ et Blender → `docs/knowledge/decisions/output-formats.md`, Q-6.

## ⛔ GATE G-7 — maillages utilisables (Jalon 7) — 2026-12-05
- Fait (T-7.1 → T-7.8, tout en option, sorties par défaut identiques au bit près, SHA-256 vérifié) : `--audit`, `--lowpoly N` (décimation + atlas UV + couleur cuite depuis les gaussiennes + carte de normales, GLB/USDZ/OBJ), `--quads N` (tout-quads fermé pour l'animation), `--keep-gaps` (STL : épaissir sans souder les fentes), `--height-m` (taille réelle AR). 86 tests verts.
- Chiffres : low poly 20k → p95 0,015-0,076 % de la diagonale, atlas sans recouvrement, USDZ 6,7-8,8 Mo ; quads 8000 → 84-85 % de valence 4, 0 intersection, p95 ≤ 0,13 % (robot : 77 %, 47 intersections) ; keep-gaps → slicer-judge inchangé sur 9 objets, témoin des deux barres à 0,8 mm séparé.
- Planche à regarder : `.local-runs/mesh/g7/planche-G7.png` (dense / low20k / quads), fichiers USDZ et OBJ à côté.
- Défaut constaté sur la planche Blender : taches sombres sur le low poly et les quads (tête du renard, sac). Diagnostic : elles disparaissent avec `--no-normal-map` et la texture couleur est propre (`.local-runs/mesh/g7/nm-compare.png`) → base tangente de la carte de normales : seul le GLB porte nos tangentes, Blender (OBJ) et sans doute les lecteurs USDZ recalculent les leurs depuis les UV (cartes en miroir, base non MikkTSpace). À corriger (tangentes MikkTSpace et cartes non miroir) avant tout passage par défaut ; d'ici là `--no-normal-map` donne un rendu propre.
- Options : A) garder tout en option (rien ne change pour l'utilisateur) ; B) corriger la base tangente, puis `--lowpoly 20000` devient le défaut des USDZ (fichiers plus légers) ; C) refuser une partie (dire laquelle).

### Réponse de Vincent — 2026-12-05
- G-7 : **B** → T-7.9.

## ⛔ GATE G-8 — relecture critique de l'export (Jalon 8) — 2026-12-05
- Constat : le dos d'un objet généré en vue unique est une brume de gaussiennes faibles (opacité 0,02-0,08 contre 0,8 en face) autour d'un cœur sombre ; notre export la lisait comme une surface → dos sombre, taché, granuleux. Le splat lui-même était propre.
- Fait (par défaut) : couleurs vues de l'extérieur (cuisson et sommets), lissage pondéré par la confiance (face inchangée : p95 0,000 % de la diagonale), `--roughness`, `--haze-smoothing` ; STL inchangé au bit près ; 89 tests verts.
- À regarder : `.local-runs/fluxforge-owl/avant-apres-J8.png` (splat / avant / après) et `owl-v2.usdz` ; galerie `.local-runs/mesh/g8/galerie.png`.
- Options : A) garder ; B) aller plus loin sur le dos — générer une vue arrière (Fluxforge) et la reprojeter là où la confiance est faible (`plan/17-export-critique.md` §17.3) ; C) revenir en arrière sur une partie (dire laquelle).
- Suite (2026-12-05, réponse « go » à la piste B) : **T-8.7 faite** — `idol export --back-view dos.png`. Dos de la chouette généré en image-to-image (Fluxforge Klein 9B), reprojeté : `.local-runs/fluxforge-owl/vue-dos-avant-apres.png` (image du dos / avant / après / face inchangée), `owl-dos.usdz`. G-8 reste ouverte : garder les défauts du Jalon 8 ? suite = flancs (±90°) ou forme depuis la silhouette du dos ?
- **Décision (2026-12-13) : défauts du Jalon 8 gardés ; suite = T-8.8.** G-8 fermée. 0.4.0 publiée avant.

## ⛔ GATE G-9 — maillages propres et forme du dos (T-8.8) — 2026-12-26
- La forme par défaut de tous les exports change ; une seconde image donne un dos en volume.
- À regarder : `.local-runs/mesh/g9/avant-apres.png` (STL 0.4.0 / maintenant), `.local-runs/mesh/g9/chouette-fusion.png`, et `owl.usdz` / `owl.stl` à côté.
- Options : A) garder ; B) garder sauf une partie (dire laquelle) ; C) essayer d'abord la fusion sur d'autres objets.

### Réponse de Vincent — 2026-12-26
- G-9 : **A** (« ok c'est pas mal ») → version 0.5.0 préparée, non publiée.
