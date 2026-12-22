---
id: inputs
title: Relier une surface au moteur de rendu
description: Fixer les unités physiques et choisir entre filtrage et échantillonnage de trajets.
section: Intégration
order: 3
sourceRevision: 2
---

## Décrire le point de sortie {#query}

Incluez `<cybssrdf/core/features.hpp>`. Construisez une `LocalSurfaceQuery` au point où la lumière sort de l’objet. Fournissez à `makeSurfaceQuery` un repère orthonormé aligné sur les directions de courbure principale ou renseignez directement les champs locaux.

| Champ | Convention |
| --- | --- |
| `optical` | Albédo diffus RVB, anisotropie, libre parcours moyen RVB et indice de réfraction. Les préréglages utilisent le centimètre, sauf si vous demandez une autre unité. |
| `geom.kappa1`, `geom.kappa2` | Courbures principales signées le long de la tangente et de la bitangente, en inverse d’une longueur. Une sphère utilise +1/r. |
| `geom.thickness` | Distance à la face opposée selon la normale dirigée vers l’intérieur |
| `geom.thicknessAvg` | Distance moyenne dans un cône étroit autour de cette direction |
| `viewLocal` | Direction sortante unitaire dans l’ordre tangente, bitangente, normale |

Toutes les longueurs d’une requête partagent une même unité et les courbures utilisent son inverse. Les résultats ne dépendent pas de ce choix, mais un préréglage dans une unité et une épaisseur dans une autre multiplient le rayon de diffusion par leur rapport. Les préréglages sont en **centimètres** par défaut : une lame de 2 mm vaut `0.2`. Si votre moteur fonctionne en mètres, demandez le préréglage en mètres avec `getMaterialPreset(preset, kMeterUnits)`, ou `cybssrdfGetMaterialPreset(preset, CYBSSRDF_METER_UNITS)` dans Slang. Toute autre unité se donne par le nombre d’unités dans un mètre. Appelez `packFeatures(q)` pour obtenir les 16 flottants de [l’inférence GPU](doc:vulkan#session). La longueur de référence est le plus grand libre parcours moyen des trois canaux.

## Filtrer l’éclairage en temps réel {#filter}

`evalRealTime` renvoie deux couples de rayons et des décalages en unités du monde. Filtrez l’éclairage incident selon ces empreintes, multipliez chaque résultat par `lobe0WeightRgb` ou `lobe1WeightRgb`, puis additionnez les contributions. La somme des poids vaut déjà `frontReflectance`. Utilisez `backlitTransmittance` pour la lumière arrière. Le moteur gère la visibilité, l’éclairage et la conversion des rayons en pixels.

## Échantillonner un trajet {#sampling}

Transmettez à `samplePathTrace` quatre variables uniformes indépendantes dans [0, 1). Décalez le point selon la tangente et la bitangente de `tangentOffsetWorld`, puis sondez la géométrie. Utilisez `sampleBacklit` pour choisir la branche et tenez compte de `backlitSelectProb` dans votre estimateur.

`pdfWorld` exprime une densité par unité **d’aire du plan tangent**. Convertissez-la dans la mesure des autres stratégies avant de les combiner. `frontTransmittance` inclut déjà la division par la densité spatiale. Une seconde division biaise le résultat. Consultez [l’exemple CPU](doc:cpu#example) ou [l’intégration Slang](doc:vulkan#inline).
