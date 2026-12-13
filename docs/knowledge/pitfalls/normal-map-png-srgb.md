# Carte de normales PNG marquée sRGB : taches qui changent d'une carte UV à l'autre

**Symptôme** (2026-12-05, revue G-7, rendu Blender de l'OBJ low poly) : taches sombres à bords nets sur le
renard et le sac, bords qui suivent ceux des îlots de l'atlas ; elles disparaissent avec `--no-normal-map`, la
texture couleur est propre.

**Fausse piste** : la base tangente. Mesurée contre le MikkTSpace de Blender sur l'OBJ : 0,1° d'écart médian,
1,2° au p95, 14 signes de bitangente différents sur 60 000 coins.

**Cause** : `RGBAImage.writePNG` étiquette tout en sRGB (morceau `sRGB`) ; l'import OBJ de Blender lit donc la
carte de normales en sRGB. Le plat 0,5 devient 0,21 : normale penchée d'environ 35°, dans une direction qui dépend
de l'orientation de chaque îlot dans l'atlas (rotations du rangement) → une teinte par îlot.

**Correction** : `writePNG(…, linear: true)` / `pngData(linear: true)` pour la carte de normales (profil ICC
linéaire, pas de morceau sRGB) ; Blender la lit « Linear Rec.709 ». USDZ (`sourceColorSpace = "raw"`) et glTF
(normales linéaires par la spécification) n'étaient pas touchés, mais le fichier est désormais juste partout.
Test : `MeshToolsTests/normalMapPNGIsNotTaggedSRGB`.
