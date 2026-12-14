---
id: bake
title: Entraîner un modèle de matériau
description: Produire les marches aléatoires, ajuster le budget et enregistrer le modèle.
section: Démarrage
parent: overview
order: 2
sourceRevision: 1
---

## Produire un petit fichier {#first}

Après la [compilation CPU](doc:build#cpu), lancez cette commande depuis la racine du dépôt. Les huit mises à jour permettent de parcourir toutes les étapes. Prévoyez un entraînement plus long avant de juger la qualité visuelle.

```sh
./build/cpu-release/cybssrdf-bake --backend cpu --preset tiny --material skin --steps 8 --batch 64 --output build/cpu-release/smoke.cybssrdf
```

Le terminal affiche le périphérique choisi, la perte et le chemin du fichier. Avec 64 exemples par étape et 32 trajets par exemple, cet essai simule 16 384 trajets. [Chargez le fichier en C++](doc:cpu#example).

## Régler le budget d’entraînement {#options}

| Option | Par défaut | Effet |
| --- | --- | --- |
| `--backend` | `auto` | Essaie le GPU si disponible à la compilation, puis le CPU. Imposez `cpu` ou `gpu` pour les comparaisons. |
| `--preset` | `balanced` | Couches cachées de `tiny` 2 × 16, `balanced` 2 × 32 ou `ultra` 3 × 48. |
| `--material` | `universal` | Variez les matériaux ou choisissez `skin`, `wax`, `marble`, `jade` ou `leaf`. |
| `--steps` | 400 | Nombre de mises à jour de l’optimiseur |
| `--batch` | 4096 | Exemples par mise à jour |
| `--walks` | 32 | Trajets aléatoires par exemple. Une valeur élevée réduit le bruit des cibles et augmente le coût. |
| `--lr` | 0.003 | Taux d’apprentissage d’Adam |
| `--seed` | 42 | Graine pour répéter un calcul avec le même moteur |
| `--device` | vide | Filtre sur une partie du nom du périphérique Vulkan |
| `--output` ou `-o` | `model.cybssrdf` | Chemin dans un dossier existant accessible en écriture |

## Entraîner avec Vulkan {#gpu}

```sh
./build/vk-release/cybssrdf-bake --backend gpu --preset balanced --material skin --steps 400 --batch 4096 --walks 32 --output skin.cybssrdf
```

Ce réglage demande 52 428 800 trajets. Si vous avez plusieurs GPU, sélectionnez-en un avec `--device`. Pour passer au CPU, adaptez le dossier de l’exécutable et l’option `--backend`. Un lot plus petit réduit la mémoire nécessaire. Observez la convergence avant de réduire le nombre d’étapes.

## Entraîner depuis une application {#api}

Incluez `<cybssrdf/bake/baker.hpp>` et transmettez un `BakeConfig` à `bakeModel`. En cas de succès, `BakeResult` contient `model` et `stats`. Consultez `stats.usedBackend` et `stats.finalBreakdown` pour distinguer un repli sur le CPU d’un problème d’apprentissage. Appelez `saveModelToFile` depuis `<cybssrdf/core/serializer.hpp>` et contrôlez le statut renvoyé.
