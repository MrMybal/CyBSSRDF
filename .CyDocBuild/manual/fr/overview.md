---
id: overview
title: Comment la lumière traverse une surface
description: Choisir une méthode de diffusion pour la peau, la cire, le marbre, le jade ou une feuille.
section: Démarrage
order: 0
sourceRevision: 1
---

## Observer la scène {#scene}

Dans un matériau translucide, la lumière peut ressortir à distance de son point d’entrée. La fonction de distribution de la réflectance bidirectionnelle à la surface (BSSRDF) décrit ce transport. Observez la lumière qui traverse la forme mince au centre, puis la face ombragée de la sphère pleine.

```image
{"id":"scene","src":"assets/renders/cybssrdf_pt.png","alt":"De gauche à droite, une sphère de peau, une lame d’épaisseur variable et un cylindre de cire éclairés à contre-jour","controls":"minimal"}
```

CyBSSRDF entraîne un petit réseau de neurones à partir de marches aléatoires dans le volume. Au rendu, le réseau reçoit les propriétés optiques, l’épaisseur, la courbure et la direction de vue. Votre moteur fournit la géométrie et l’éclairage. [Comparez cette vue](doc:compare#reference) avec une marche aléatoire.

## Choisir un parcours {#workflow}

| Objectif | Point de départ | Résultat |
| --- | --- | --- |
| Essayer un modèle sans GPU | [Compiler les outils CPU](doc:build#cpu) et [entraîner un modèle de peau](doc:bake#first) | Un fichier `.cybssrdf` portable |
| Filtrer la lumière en rastérisation | [Évaluer une requête](doc:cpu#example) | Poids RVB, rayons, décalages et transmission à contre-jour |
| Échantillonner un trajet dans une surface | [Utiliser l’échantillonneur](doc:inputs#sampling) | Décalage tangent, densité de probabilité et choix de branche |
| Intégrer Vulkan | [Enregistrer des commandes](doc:vulkan#session) | Inférence par lot ou dans le shader |

Pour obtenir une référence sans entraînement, créez une [session Burley](doc:cpu#baseline). Pour un problème de luminosité ou de shader, consultez le [guide de dépannage](doc:help).
