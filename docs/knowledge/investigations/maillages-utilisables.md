# Investigation — rendre nos maillages utilisables (USDZ/AR, STL) : écarts et fiches candidates

**Contexte** (2026-12-05). Étude des pratiques courantes de nettoyage, retopologie, dépliage UV, cuisson
de textures et préparation à l'impression appliquées aux maillages issus de générateurs 3D, confrontées à
notre chaîne `Export/` (0.3.4). Rien n'est mesuré ici : chaque fiche porte sa porte chiffrée.

## Ce que fait notre chaîne aujourd'hui
- Surface : champ d'extinction exact (192 cellules), solide = invisible d'en haut et de côté à T 0,5, plus
  grande composante, cavités remplies → surface nets (quads) → 60 Taubin globaux.
- GLB/USDZ : 120-330 k triangles **non décimés** (mesuré le 2026-12-05 à 192 cellules : renard 123 k, avocat 194 k, sac à dos 327 k ; USDZ 10 / 16 / 27 Mo), sommets partagés (GLB indexé ; USDZ : points partagés, UV
  `faceVarying`), normales lissées par sommet, couleurs par sommet (GLB) ou atlas à une case 4×4 texels par
  quad (USDZ), matériau mat double face, pas de carte de normales, pas de LOD, 1 unité = 1 m, objet ~1 m.
- STL : + épaisseur minimale 1,2 mm par fermeture/ouverture morphologique, base plate ou socle, décimation
  quadrique à 200 k triangles (condition de lien), contrôles étanche/manifold/coquilles, mm, plein.

## Pratiques établies, et où nous en sommes
| Pratique courante | Chez nous | Écart |
|---|---|---|
| Temps réel/AR : maillage **bas-poly** — 5-12 k (mobile, personnage), 20-30 k (cas courant, plafond ~30 k), 500-1 000 (accessoires) | 120-330 k | **majeur** |
| Décimer **avant** de déplier (≤ 300 k, sinon dépliage lent et coutures en trop) | pas de dépliage | majeur |
| Vrai dépliage UV (îlots, coutures sur les faces cachées, utilisation ~75-80 % et densité de texels homogène à ±10 % : ordres de grandeur indicatifs) | atlas 4×4 texels par quad | majeur |
| Cuisson haut → bas : couleur (diffuse sans éclairage) **et carte de normales** (2K jeu, 4K héros ; normales en non-couleur, seule l'albédo est sRGB), rayon de projection borné (~0,01 de l'objet) contre les pics | couleur par sommet, pas de normal map | majeur |
| Échelle de LOD (du dense au très bas) pour choisir la densité | aucune | moyen ; le décimateur existe |
| Souder les sommets, lisser les normales, transformations identité | fait | aucun |
| Matériau opaque (la transparence crée des artefacts de profondeur dans les moteurs) | opaque | aucun |
| Échelle réelle plausible pour l'AR (personnage 1,8 m, objet à sa taille) | ~1 m pour tout | petit, option |
| Remesh volumique avant toute retopologie (insuffisant pour la production, adapté à l'impression et à la retexture) | c'est notre surface | confirme |
| Lissage **local** (zones bruitées) plutôt que global ; arêtes vives gardées (contour dual plutôt que marching cubes sur les objets durs) | 60 Taubin globaux | moyen (objets à arêtes) |
| Impression : maillage dense gardé (500 k suffisent au filament ; 4-8 M pour la résine), étanche, 0 arête non-manifold, une pièce, **0 auto-intersection**, unités mm, base intégrée = pas de radeau, plein (personne n'évide) | 200 k, étanche, manifold, 1 coquille, mm, base ; auto-intersections non vérifiées | petit |
| Contrôles de qualité : triangles dégénérés, triangles en aiguille (%), triangles retournés (%), trous, morceaux | trous et morceaux seulement | petit, peu coûteux |
| Doigts et parties fines : premier défaut regardé | fermeture à 1,2 mm → colle ce qui est séparé de < 1,2 mm | **risque** à mesurer |
| Impression couleur : OBJ/3MF avec couleurs par sommet | STL sans couleur | option |
| Symétrie forcée avant retopologie (les sources sont asymétriques) | aucune | option, faible |
| Découpe en pièces avec tenons (jeu d'assemblage à prévoir) | aucune | idée |
| Éclairage cuit dans l'albédo (ombres de la photo) → retrait de l’éclairage (delighting) | nos couleurs de Gaussiennes portent l'éclairage de la photo, rendu PBR par-dessus | connu, ouvert |

Algorithmes ouverts cités comme références : décimation quadrique (déjà chez nous), xatlas (dépliage +
empaquetage), Instant Meshes (quads grossiers), AutoRemesher (quads, meilleur après un remesh fin),
QuadriFlow (médiocre sur ces maillages), contour dual sur données signées (arêtes vives). Aucune retopologie
automatique n'atteint la qualité de production ; le détail fin passe dans une carte de normales.
Pour l'AR statique, la décimation suffit ; **l'animation** (rig, skinning) demande des quads : 5-10 k quads soudés,
une coquille, sans pointes, parties fines séparées, quads gardés dans le fichier (USD et OBJ les gardent, glTF
triangule). Plan d'exécution : `plan/16-maillages.md` (Jalon 7).

## Fiches candidates (ordre proposé)
1. **USDZ/GLB bas-poly cuit** (une seule fiche : la décimation seule ne suffit pas — `TriangleMesh`/`Decimation`
   ne portent ni couleur ni quads, et des couleurs par sommet sur ~15 k sommets perdent l'essentiel du détail).
   Décimation quadrique vers 30 k (`--max-triangles` pour `--glb/--usdz`) → dépliage UV (cartes + empaquetage,
   port de xatlas ou équivalent maison) → couleur cuite en 2K depuis le champ de couleur des Gaussiennes, bords
   d'îlots dilatés. Étape intermédiaire possible : atlas par triangle échantillonné dans ce champ.
   Porte : écart de surface au maillage dense (Hausdorff et moyen, % de l'étendue), taille USDZ, utilisation de
   l'atlas et dispersion de densité de texels (seuils indicatifs ci-dessus), rendu côte à côte sur renard, avocat,
   sac à dos.
2. **Carte de normales** cuite depuis la surface dense (tangentes MikkTSpace, non-couleur, rayon borné à
   ~1 % de l'objet). Porte : écart d'image rendu bas-poly + normal map contre rendu dense, mêmes vues.
3. **Audit de maillage** dans `PrintReport` (et pour GLB/USDZ) : dégénérés, aiguilles, retournés,
   auto-intersections. Porte : 0 sur les 6 objets imprimables.
4. **Parties fines** — épaisseur minimale qui épaissit sans refermer les fentes séparant deux parties
   (doigts) : aujourd'hui `enforceThickness` ferme toute fente < 2r = 1,2 mm. Porte : `slicer-judge` PASS et
   doigts séparés sur un personnage.
5. **Arêtes vives** — lissage pondéré par la courbure ou contour dual pour les objets durs. Porte : angle dièdre
   moyen sur les arêtes vives d'un objet dur témoin, volume conservé à 1 %.
6. Options : échelle réelle AR, export couleur OBJ/3MF, grille plus fine pour la résine (192 plafonne le détail
   plus que la décimation), symétrie, matériau non éclairé contre l'éclairage cuit.
