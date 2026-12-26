# Le dos d'un splat en vue unique est une brume : ne pas le lire comme une surface

**Symptôme** (2026-12-05, chouette en céramique) : face fidèle ; dos du maillage sombre, taché, granuleux ; le splat
rendu tel quel a pourtant un dos uni.

**Mesure** : sur la face (vue par l'image), couche externe d'opacité 0,73-0,85, échelle 0,003 ; au dos (inventé),
opacité **0,02-0,08**, échelle ~0,01, sur ~0,15 de profondeur, autour d'un cœur opaque sombre (luminance 0,17-0,20).
Un visualiseur compose toute la brume : couleur de la brume. Notre surface à transmittance 0,5 tombe *dans* la
brume (position bruitée), les couleurs par sommet moyennaient par κ tout le voisinage (cœur compris : luminance
0,40, p10 0,22), la cuisson regardait une tranche de ±1 % autour de la surface (luminance 0,34, p10 0,16).

**Correction** (Jalon 8, `plan/17-export-critique.md`) :
- couleur = composition de la colonne vue de l'extérieur le long de la normale (`SplatRayColor.seen`), pour la
  cuisson comme pour les couleurs par sommet ; rayons coupés à la boîte des gaussiennes et arrêtés une fois opaques ;
- passes de Taubin pondérées par l'opacité de pointe locale (`confidenceSmoothing`, 200 par défaut) : la face ne
  bouge pas (p95 0,000 % de la diagonale), le dos se lisse (p95 0,125 %) ;
- depuis le 2026-12-26 : la densité est moyennée dans la brume **avant** le seuil (`HazeField.calmed`), y compris pour le
  STL ; `confidenceSmoothing` passe à 800 avec une coupure plus basse. Lisser la surface après coup ne suffisait pas :
  bosses de 6-10 cellules et tunnels naissent du seuil sur une densité bruitée ;
- non retenu : moyenne de rayons décalés dans la brume (aucun gain visible, 3,6× le temps).

**À retenir** : l'opacité locale dit ce que le modèle a *vu*. Tout traitement « qualité » (lissage, couleur,
plus tard reprojection d'une vue arrière générée) doit se régler sur elle.
