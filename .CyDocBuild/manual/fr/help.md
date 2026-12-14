---
id: help
title: Dépanner la compilation ou le rendu
description: Identifier une dépendance absente, un repli sur le CPU ou un problème de chargement.
section: Analyse
parent: compare
order: 7
sourceRevision: 1
---

## CMake ne trouve pas CyNNL {#configure}

Vérifiez que `CYNNL_DIR` contient le `CMakeLists.txt` principal de CyNNL et pointe sur [la révision attendue](doc:build#source). Après un changement de compilateur, configurez dans un dossier neuf. Si seul `slangc` manque, renseignez `CYNNL_SLANGC_PATH` ou commencez par `cpu-release`.

## L’entraînement s’exécute sur le CPU {#backend}

Le mode automatique peut réessayer sur le CPU après une erreur GPU. Lancez l’exécutable de `vk-release` avec `--backend gpu` pour voir cette erreur. Vérifiez le filtre de nom et le pilote, puis lisez le nom du périphérique affiché à la fin. Si un programme SPIR-V manque, vérifiez les [fichiers externes](doc:vulkan#external) ou recompilez en intégrant les shaders.

## Le chargement du fichier échoue {#file}

Lisez `status().message`. Un écart de CRC indique que les octets diffèrent de ceux du fichier d’origine. Recopiez le fichier ou relancez l’entraînement. Un format non pris en charge demande un lecteur compatible. Conservez l’original jusqu’au chargement réussi du nouveau fichier.

## La surface est trop claire ou trop sombre {#lighting}

Commencez par la lame plane vue de face de [l’exemple C++](doc:cpu#example). Vérifiez l’épaisseur par rapport au libre parcours moyen du matériau, puis l’orientation du repère et les signes des courbures. Évitez de multiplier deux fois par la réflectance en combinant les lobes. Pour les trajets, vérifiez la [densité d’échantillonnage et la probabilité de branche](doc:inputs#sampling).
