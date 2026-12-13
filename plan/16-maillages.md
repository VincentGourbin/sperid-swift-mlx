# 16. Jalon 7 — Maillages utilisables : temps réel/AR, animation, impression

> Rév. 1 du 2026-12-05. Constat et pratiques : `docs/knowledge/investigations/maillages-utilisables.md`.
> Hors du modèle : rien ici ne touche au débruiteur ni aux décodeurs. Tout est **opt-in** : `idol export
> --glb/--usdz/--stl` sans les nouvelles options reste au bit près (les apps hôtes dépendent d'`IdolCore`).
> Changer un défaut = décision de Vincent à la GATE G-7. **G-7 (2026-12-05) : option B** — carte de normales en PNG linéaire, puis l'USDZ par défaut = maillage léger texturé (T-7.9).

## 16.1 Trois usages, trois maillages

| Usage | Maillage | Densité | Texture | Fichier |
|---|---|---|---|---|
| Temps réel / AR (Quick Look, moteurs) | triangles, décimé | 10-30 k triangles (LOD au choix) | couleur 2K cuite + carte de normales | `.usdz`, `.glb` |
| Animation (rig, skinning) | **quads**, soudés, sans pointes ni fentes collées | 5-10 k quads | idem | `.usdz` (quads gardés), `.obj` (quads gardés) ; `.glb` triangule |
| Impression | dense, plein, étanche | 200 k-500 k (FDM), plus pour la résine | aucune (ou couleur par sommet : `.obj`) | `.stl` |

Hors périmètre : squelette, poids de skinning, segmentation sémantique, symétrie forcée (option tardive).

## 16.2 Socle commun (dans cet ordre, chaque brique sert aux suivantes)
1. **BVH** de triangles : rayon (premier impact, distance bornée) et point le plus proche. Sert à l'audit, aux
   métriques, à la cuisson et à la projection des quads.
2. **Métriques** (portes chiffrées de tout le jalon) : écart d'un maillage candidat au maillage dense, dans les
   deux sens, en % de la diagonale de la boîte (moyenne, p95, max) ; audit : triangles dégénérés (aire nulle),
   en aiguille (angle min < 5°), retournés (normale opposée à celle du dense au point le plus proche),
   auto-intersections (paires de triangles non voisins qui se coupent), arêtes de bord, non-manifold, morceaux ;
   pour les quads : part de quads, part de sommets de valence 4.
3. **Type interne `PolyMesh`** : positions soudées, faces de 3 ou 4 sommets, UV par coin avec leur propre
   indexation (les coutures ne dupliquent pas les positions). Seul l'écrivain GLB duplique les sommets aux
   coutures (glTF l'impose). Découper plus tôt casse la décimation et le rig.

## 16.3 Temps réel : décimer → déplier → cuire → écrire
- **Décimation** : la quadrique existante (`Decimation`, lien conservé) sur la surface dense triangulée, vers
  `--lowpoly N` triangles. Échelle de LOD = plusieurs N.
- **Dépliage** (logique xatlas, réécrite) : cartes par croissance de régions (cône de normales + compacité),
  paramétrisation conforme (LSCM, gradient conjugué), découpe d'une carte dont la distorsion dépasse un seuil,
  empaquetage par rastérisation (skyline, rotations 90°), marge de 2-4 texels. Mesures : utilisation de l'atlas,
  dispersion de la densité de texels (écart-type / moyenne).
- **Cuisson couleur depuis les Gaussiennes, pas depuis le maillage dense** : les couleurs du dense viennent d'un
  champ 192³ flouté deux fois ; cuire depuis lui n'apporterait rien aux couleurs par sommet. Par texel : point
  sur la surface basse, rayon le long de la normale lancé depuis l'extérieur (distance bornée), composition
  alpha des Gaussiennes traversées (index spatial des Gaussiennes), comme un rendu 3DGS orthogonal à la surface.
- **Carte de normales** : normale du dense au point d'impact (BVH), en espace tangent (tangentes par sommet
  dérivées des UV, écrites dans le GLB pour que le client n'en recalcule pas d'autres) ; non-couleur ;
  convention OpenGL (vert vers +v) ; rayon borné à ~1 % de l'objet contre les pics.
- **Dilatation** des îlots dans la marge (pas de couture noire au mip-mapping).
- **Écrivains** : GLB (`TEXCOORD_0`, `TANGENT`, `baseColorTexture` sRGB, `normalTexture` linéaire, PNG
  embarqués) ; USDZ (UV `faceVarying`, `UsdUVTexture` couleur sRGB + normale `raw`, `scale (2,2,2,1)`,
  `bias (-1,-1,-1,0)`) ; OBJ + MTL + PNG (quads gardés).

## 16.4 Animation : quads
- **Candidat bon marché d'abord** : surface nets produit déjà des quads purs. Grille grossière dimensionnée
  pour le nombre de quads visé, sommets projetés sur le dense (BVH), lissage tangentiel (relaxation qui reste
  sur la surface). Porte ci-dessous.
- **Sinon** (borné dans le temps) : remaillage aligné sur un champ d'orientation 4-RoSy (logique Instant
  Meshes : champ d'orientation lissé en multirésolution, champ de positions, extraction, nettoyage des
  non-quads). Échec = mesure consignée « non adoptée ».
- Exigences d'animation : sommets soudés, une coquille, pas de pointes, parties fines non collées, quads
  gardés dans le fichier, échelle réelle optionnelle (`--real-height-m`).

## 16.5 Impression
- **Fentes fines** : l'épaisseur minimale actuelle (fermeture de rayon r) colle toute fente < 2r (doigts).
  Option qui épaissit les parties fines sans refermer les fentes entre parties distinctes. Témoin synthétique :
  deux barres à 0,8 mm l'une de l'autre restent deux.
- **Audit** ajouté au `PrintReport` (dégénérés, aiguilles, auto-intersections).
- Plus tard : grille plus fine pour la résine, couleur par sommet en `.obj` pour les imprimantes couleur.

## 16.6 Portes (objets témoins : renard, avocat, sac à dos, robot, échecs, dragon, bonhomme de neige)
| Brique | Porte |
|---|---|
| BVH, métriques | tests synthétiques exacts (sphère, cube, paire qui se coupe) |
| Bas-poly 30 k | écart au dense : p95 ≤ 0,5 %, max ≤ 2 % de la diagonale ; 0 retourné, 0 auto-intersection ; étanche |
| Dépliage | utilisation ≥ 60 % ; dispersion de densité ≤ 25 % ; 0 chevauchement (rastérisation) |
| Cuisson couleur | rendu du maillage texturé contre rendu du splat, même vue : écart d'image plus faible qu'avec les couleurs par sommet du dense |
| Carte de normales | sphère bosselée synthétique : bas-poly + carte ≈ dense (écart de normale moyen < 5°) ; signe vérifié en rendu |
| Quads | ≥ 95 % de quads, ≥ 80 % de valence 4, étanche, manifold, écart p95 ≤ 1 %, 5-10 k quads |
| Fentes | témoin des deux barres ; `slicer-judge` sans régression sur les objets imprimables |
| Défaut inchangé | export sans option = mêmes octets qu'avant (empreinte SHA-256 de 3 objets) |

## 16.7 Fiches
T-7.1 BVH + métriques + audit (`idol mesh-audit`) · T-7.2 `PolyMesh` + bas-poly (`--lowpoly`) · T-7.3 dépliage ·
T-7.4 cuisson couleur + normales · T-7.5 écrivains GLB/USDZ/OBJ texturés · T-7.6 quads pour l'animation ·
T-7.7 fentes fines (STL) · T-7.8 options (échelle réelle, LOD, OBJ couleur) · ⛔ G-7 revue visuelle.
Sous la ligne : arêtes vives (lissage pondéré par la courbure), symétrie, résine.
