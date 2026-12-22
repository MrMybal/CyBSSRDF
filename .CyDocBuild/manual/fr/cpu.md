---
id: cpu
title: Charger et interroger un modèle en C++
description: Lire un modèle, évaluer une lame mince et passer à la référence analytique.
section: Intégration
parent: inputs
order: 4
sourceRevision: 2
---

## Évaluer une lame de 2 mm {#example}

Liez ce programme à [cybssrdf::core](doc:build#link). Passez le chemin d’un [modèle de peau entraîné](doc:bake#first) comme seul argument. Le programme affiche les trois coefficients de transmission pour une vue perpendiculaire à une lame plane.

```cpp
#include <cybssrdf/core/serializer.hpp>
#include <cybssrdf/core/session_cpu.hpp>
#include <cstdio>

int main(int argc, char** argv) {
    using namespace cybssrdf;
    if (argc != 2) return 2;
    auto model = loadModelFromFile(argv[1]);
    if (!model.ok()) {
        std::fprintf(stderr, "%s\n", model.status().message.c_str());
        return 1;
    }
    auto session = CpuBssrdfSession::create(&model.value());
    if (!session.ok()) return 1;
    LocalSurfaceQuery q{};
    q.optical = getMaterialPreset(MaterialPreset::HumanSkin);
    q.geom = {0.0f, 0.0f, 0.2f, 0.2f}; // centimetres, like the preset
    q.viewLocal = {0.0f, 0.0f, 1.0f};
    auto result = session.value().evalRealTime(q);
    if (!result.ok()) return 1;
    auto t = result.value().backlitTransmittance;
    std::printf("T_rgb = %.4f %.4f %.4f\n", t.x, t.y, t.z);
    return 0;
}
```

La session conserve un pointeur vers le modèle. Gardez celui-ci en vie à une adresse fixe jusqu’à la destruction de la session. Pour plusieurs requêtes, allouez un résultat par entrée et appelez `evalRealTimeBatch` ou `evalDecodedBatch`. Vérifiez chaque `Status` avant de lire les résultats. Utilisez une session distincte par évaluation simultanée pour isoler les espaces de travail.

## Utiliser Burley sans modèle {#baseline}

```cpp
cybssrdf::CpuBssrdfSessionCreateInfo info{};
info.backend = cybssrdf::Backend::AnalyticalBurley;
auto baseline = cybssrdf::CpuBssrdfSession::create(nullptr, info);
```

Évaluez les mêmes requêtes et [comparez les deux méthodes](doc:compare#burley). Seule une session CPU neuronale accepte `evalRawOutputsBatch`. Allouez pour cet appel 16 flottants d’entrée et 16 de sortie par échantillon et respectez la limite `maxBatchSize`.

## Conserver le modèle {#format}

Utilisez `serializeModel` et `deserializeModel` pour les données en mémoire. Le format 1 contient un en-tête de 64 octets, 96 octets de métadonnées et un réseau CyNNL. Deux CRC32 couvrent respectivement les 44 premiers octets de l’en-tête et la charge utile. Vérifiez le fichier avec `loadModelFromFile` avant de remplacer un modèle en service. Conservez la session précédente si le chargement échoue.
