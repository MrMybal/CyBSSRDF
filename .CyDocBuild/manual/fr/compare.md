---
id: compare
title: Comparer les rendus
description: Interpréter la scène à contre-jour, les temps de calcul et la carte d’erreur.
section: Analyse
order: 6
sourceRevision: 3
---

## Reproduire la comparaison {#run}

Après la [compilation Vulkan](doc:build#gpu), lancez le banc d’essai sur un périphérique prenant en charge les adresses de tampons.

```sh
./build/vk-release/cybssrdf-bench --dump-images build/manual-renders --spp 4 --dump-width 640
```

Par défaut, le banc entraîne les réseaux Universal sur 600 étapes. `--spp 4` règle les échantillons par pixel pour les chronométrages en 1080p et 1440p. La passe de qualité ci-dessous utilise des nombres fixes d’échantillons et produit cinq fichiers PPM. Utilisez `--device` pour sélectionner le GPU et `--skip-ultra` pour omettre le réseau le plus large.

## Marche aléatoire et Balanced {#reference}

Déplacez le séparateur sur la sphère pour comparer la référence au rendu neuronal. La référence suit chaque marche jusqu’à sa sortie du matériau, avec 512 échantillons par pixel. Balanced échantillonne les trajets à raison de 32 échantillons par pixel. Les plus grands écarts se trouvent sur le cylindre de cire et sur le bord lointain du sol. Sur le cylindre, la scène éclaire toute la lumière transmise depuis un seul point de sortie, ce qui est trop lumineux quand le dos est courbe.

```image
{"id":"reference","src":"assets/renders/gt_random_walk.png","compare":"assets/renders/cybssrdf_pt.png","labels":["Marche aléatoire","Balanced · Mode 1"],"alt":"Transport de référence et transport appris sur les mêmes trois objets","controls":"minimal"}
```

## Ce que change Burley {#burley}

Comparez la lame centrale et le bord du cylindre de cire. L’approximation analytique donne une teinte rose à la lame. Dans l’image neuronale, le contre-jour éclaire davantage sa silhouette.

```image
{"id":"baseline","src":"assets/renders/burley_dipole.png","compare":"assets/renders/cybssrdf_pt.png","labels":["Burley","Balanced · Mode 1"],"alt":"Rendus analytique et neuronal sous le même éclairage","controls":"minimal"}
```

## Lire la carte d’erreur {#error}

Le bleu indique de faibles écarts et le jaune les plus grands. La carte calcule la moyenne des erreurs absolues par canal divisées par la valeur absolue de référence majorée de 0,05, puis multiplie par 2,5 et borne le résultat. Elle inclut le bruit d’échantillonnage. À scène identique, un PSNR plus élevé et une erreur quadratique moyenne relative plus faible indiquent une meilleure correspondance. Étudiez la zone à contre-jour séparément de l’image entière.

```image
{"id":"error","src":"assets/renders/error_vs_gt.png","alt":"Les fausses couleurs signalent les plus grands écarts sur les objets et le sol","controls":"minimal"}
```

## Observer les faibles épaisseurs {#closeup}

Cette vue rapprochée utilise le modèle Balanced. Suivez la variation d’épaisseur de gauche à droite sur la lame centrale. Comparez les temps à résolution, budget d’échantillonnage, moteur d’inférence et taille de modèle identiques.

```image
{"id":"detail","src":"assets/renders/cybssrdf_backlit_ear.png","alt":"Gros plan sur la lame mince entre les bords de la sphère et du cylindre","controls":"minimal"}
```
