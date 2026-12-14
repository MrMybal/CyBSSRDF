---
id: build
title: Compiler la bibliothèque et les outils
description: Préparer CyNNL, choisir un préréglage CMake et retrouver les exécutables.
section: Démarrage
parent: overview
order: 1
sourceRevision: 1
---

## Récupérer les sources {#source}

Prévoyez CMake 3.23 ou ultérieur, Ninja, un compilateur C et un compilateur C++20. Sous Windows, ouvrez une invite de commandes développeur x64 de Visual Studio. Placez les dépôts côte à côte dans un nouveau dossier. Ces commandes sélectionnent la révision de CyNNL 0.4.0 utilisée par le projet.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyBSSRDF.git
cd CyBSSRDF
```

Si CyNNL existe déjà ailleurs, ajoutez `-DCYNNL_DIR=/chemin/vers/CyNNL` à la configuration. En l’absence des sources, CMake recherche un paquet CyNNL 0.4. Utilisez les sources pour suivre le parcours Vulkan ci-dessous.

## Compiler pour le CPU {#cpu}

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
```

Exécutez `./build/cpu-release/cybssrdf-bake --help` pour afficher les options d’entraînement. Cette configuration fonctionne sans Vulkan ni compilateur de shaders. Pour les symboles et assertions, configurez et compilez `cpu-debug` puis lancez `ctest --test-dir build/cpu-debug --output-on-failure`.

## Compiler pour Vulkan {#gpu}

Utilisez un pilote Vulkan 1.3 ou 1.4 et Slang. CyNNL peut trouver `slangc` dans le PATH ou télécharger la version prévue sur les plateformes prises en charge. Pour imposer un exécutable local, ajoutez `-DCYNNL_SLANGC_PATH=/chemin/vers/slangc` à la configuration.

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --preset vk-release
```

La configuration Vulkan par défaut intègre les programmes compilés. Pour les distribuer séparément, consultez [SPIR-V externe](doc:vulkan#external). Lancez [l’entraînement](doc:bake#gpu) ou le [banc d’essai](doc:compare#run) depuis la racine de CyBSSRDF.

## Lier une application hôte {#link}

Si votre application CPU définit déjà la cible `renderer`, placez la bibliothèque dans `external/CyBSSRDF` et CyNNL dans `external/CyNNL`. Réglez l’option Vulkan avant d’ajouter la bibliothèque.

```cmake
set(CYBSSRDF_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyBSSRDF)
target_link_libraries(renderer PRIVATE cybssrdf::core)
```

Liez `cybssrdf::bake` pour entraîner le réseau dans l’application. Activez Vulkan et liez `cybssrdf::vk` pour l’évaluation GPU. En sous-projet, l’outil en ligne de commande, le banc d’essai et les tests sont désactivés par défaut.
