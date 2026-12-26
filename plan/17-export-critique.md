# 17 — Jalon 8 : relecture critique de l'export (le dos inventé)

> Déclencheur (2026-12-05) : une chouette en céramique générée depuis une image Fluxforge. Face fidèle, dos sombre,
> taché et granuleux. Le splat, lui, a un dos turquoise uni : **le défaut vient de notre export**, pas du modèle.

## 17.1 Diagnostic mesuré

| Mesure (chouette, bande médiane du corps) | Face (vue par l'image) | Dos (inventé) |
| --- | --- | --- |
| Opacité moyenne des gaussiennes de la couche externe | 0,73-0,85 | **0,02-0,08** |
| Échelle moyenne | 0,003 | 0,008-0,011 |
| Luminance des gaussiennes externes | 0,5 | 0,46-0,56 |
| Luminance des gaussiennes opaques du cœur (0,14-0,30 sous la surface) | — | **0,17-0,20** |
| Luminance des couleurs par sommet (maillage dense) | 0,72 (ventre crème) | **0,40, p10 0,22** |
| Luminance de la texture cuite (low poly) | 0,67 | **0,34, p10 0,16** |

Le dos est une **brume** épaisse de gaussiennes faibles autour d'un cœur sombre. Un visualiseur compose toute la brume
depuis l'extérieur : turquoise. Nous, nous :

1. placions la surface à la transmittance 0,5 *dans* la brume : position bruitée (somme de quelques gaussiennes
   faibles), d'où le relief granuleux, que la carte de normales recopie ensuite ;
2. colorions les sommets par moyenne pondérée par κ de toutes les gaussiennes voisines, cœur sombre compris ;
3. cuisions la texture sur une tranche de ±1 % de la diagonale autour de la surface : trop peu d'opacité, donc repli
   sur les couleurs de sommets sombres, et rayons orientés par des normales bruitées.

Ce n'est pas propre à Idol : en vue unique, tous les générateurs inventent le dos, et les services corrigent en aval
(vues générées du dos puis reprojection, ré-peinture des zones manquantes, délumination de l'entrée). Ces pistes
lourdes sont listées en 17.3.

## 17.2 Corrections de ce jalon (toutes mesurées sur la chouette et la galerie)

| Fiche | Correction | Porte |
| --- | --- | --- |
| T-8.1 | **Couleur vue de l'extérieur.** La cuisson compose la colonne de gaussiennes comme un visualiseur : depuis la surface suivante le long de la normale, ou de loin, jusqu'à 10 % de la diagonale sous la surface. | Luminance médiane du dos à ±10 % de celle des flancs ; face inchangée à l'œil ; cuisson ≤ 2× plus longue. |
| T-8.2 | **Lissage selon la confiance.** Passes de Taubin supplémentaires pondérées par l'opacité de pointe locale : 1 dans la brume (≤ 0,1), 0 près d'une gaussienne ≥ 0,4. La face, opaque, ne bouge pas. | Écart dense ancien/nouveau ≤ 0,05 % de la diagonale sur les zones opaques ; dos sans grain au rendu. |
| T-8.3 | **Couleur débruitée dans la brume.** Quand aucune gaussienne traversée n'atteint 0,3 d'opacité, plusieurs rayons décalés dans le plan tangent (~1 cellule), moyennés. | Plus de mouchetures au dos ; temps ≤ 1,5× T-8.1. **Non adoptée** : aucune différence visible, cuisson 75 s au lieu de 21 s. |
| T-8.4 | **Couleurs par sommet vues de l'extérieur** (GLB dense, OBJ, `--lowpoly 0`) : même composition que T-8.1. | Luminance du dos du GLB comme T-8.1. |
| T-8.5 | **Matériau** : `--roughness r` (défaut 1, mat comme avant) pour les objets émaillés ou vernis. | `usdchecker --arkit`. |
| T-8.7 | **Vue de dos reprojetée** (`--back-view`, `ViewProjection`) : une image du dos (générée en image-to-image depuis l'image d'entrée) est recalée sur la silhouette du maillage vu de la caméra d'entrée tournée d'un demi-tour (caméra d'abord affinée sur l'image d'entrée : Idol se trompe de ~7° en lacet), sa teinte est alignée sur les zones vues, ses reflets écrêtés, puis elle est mélangée là où le splat n'est que brume ; le relief deviné y est aplani dans la carte de normales. | Recouvrement des silhouettes ≥ 0,8 ; face inchangée ; sans `--back-view`, sorties identiques au bit près. |
| T-8.8 | **En cours** : vue de dos dans l'API (`IdolResult`, `BackView`) et idol-studio — **fait** ; forme : la silhouette du dos ne contient pas la queue (elle est devant le corps, le long de l'axe de visée), il faut une vue de profil ou le relief de l'image. | IoU silhouette ≥ 0,96 ; face inchangée ; sans vue, sorties identiques au bit près. |
| T-8.6 | Galerie et défauts : rendu RealityKit avant/après sur 5 objets, `slicer-judge` inchangé, tests verts. ⛔ G-8 | Vincent. |

Défauts : T-8.1 à T-8.4 deviennent le comportement par défaut (demande de Vincent : « lance les corrections ») ;
l'ancien reste accessible (`--haze-smoothing 0` / `MeshExtractionOptions.confidenceSmoothing = 0`, `colorFromOutside = false`, `TextureBake.Options.viewFromOutside = false`). Le STL (chemin voxel séparé) n'est pas touché.

## 17.3 Pistes plus lourdes (hors de ce jalon)

- **Vue du dos générée puis reprojetée** : faite en T-8.7 pour la couleur. Restent : les flancs (vues à ±90°), et la
  forme (la silhouette du dos pourrait retailler le maillage). Mesure sur la chouette : une demande vague (« vue de
  dos ») donne une face déguisée ; une demande qui décrit le dos attendu donne un dos cohérent (6 min, Klein 9B).
- **Forme du dos** : faite en T-8.8 (2026-12-26), par une seconde génération depuis l'image de dos, fusionnée à la première
  (`SplatFusion`), et non par retaille de la silhouette, qui ne voit pas ce qui dépasse le long de l'axe de visée.
- **Délumination de l'entrée** avant Idol : un modèle d'édition retire ombres et reflets, qui sinon se cuisent dans
  les couleurs. Se fait en amont (Fluxforge sait rééclairer), sans toucher au portage.
- **Ré-peinture des texels peu fiables** (diffusion depuis les texels fiables, ou modèle d'inpainting sur l'atlas).
- **Reconstruction de surface** plutôt que lissage (champ de distance signée appris, comme les étages de raffinement
  des générateurs) : hors de portée tant qu'aucun modèle de ce type n'est porté.
- **Symétrie** gauche-droite pour les objets symétriques : seulement en option, la plupart des objets ne le sont pas.
