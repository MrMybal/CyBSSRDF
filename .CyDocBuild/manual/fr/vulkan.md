---
id: vulkan
title: Intégrer Vulkan et Slang
description: Transférer les poids, sélectionner le mode d’inférence et fournir les shaders externes.
section: Intégration
parent: inputs
order: 5
sourceRevision: 2
---

## Préparer une session {#session}

Incluez `<cybssrdf/vk/session_vk.hpp>` et liez `cybssrdf::vk`. L’application hôte gère le périphérique Vulkan, la file de commandes et la synchronisation.

1. Transmettez un `VkContext` ou `ExternalVkContext` de CyNNL, le modèle et une structure `VkBssrdfSessionCreateInfo` à `cybssrdf::vk::VkBssrdfSession::create`. Vérifiez le résultat. Gardez le périphérique en vie jusqu’à la libération de toutes les ressources associées.
2. Réservez `uploadStagingBytes()` octets dans un `StagingRange` appartenant à l’application et appelez `recordUploadWeights`. Soumettez les commandes et conservez la mémoire de transfert intacte jusqu’à la fin de la copie. Les outils peuvent appeler `uploadWeightsSync` avec une file et un pool de commandes.
3. Préparez [16 flottants par requête](doc:inputs#query). Fournissez les plages de tampons et le nombre d’échantillons à `recordInferBatch`. Allouez 16 flottants de sortie par échantillon. Synchronisez l’accès avant de lire les résultats. Consultez `activeInferBackend()`, qui dépend du périphérique et de la forme du réseau.

L’inférence par lot prend en charge FP16, DP4a, les matrices et les vecteurs coopératifs. `recordEvalInline` accepte les adresses de tampons sur le périphérique (BDA) ou les liaisons de tampons. Laissez `outputDecoded` à faux pour conserver toutes les sorties brutes avant décodage. Passez-le à vrai pour recevoir les paramètres décodés, dans l’ordre indiqué à côté de `recordEvalInline` dans `session_vk.hpp`. Le poids du second lobe vaut un moins celui du premier.

## Évaluer dans un shader {#inline}

Ajoutez les dossiers des deux modules publics Slang aux chemins d’importation. Pour BDA, vérifiez `bdaInlineActive()` et `inlineAddresses()`, puis liez le descripteur de `inlineDescBuffer()`. Renseignez la géométrie et la vue dans `q` avant cet appel.

```hlsl
import cynnl;
import cybssrdf;

CyBssrdfRealTimeResult shadeSkin(
    CynnlInlineEvalDesc desc, CynnlInlineAddresses net,
    CyBssrdfSurfaceQuery q)
{
    q.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_SKIN); // centimetres
    CyBssrdfDecodedParams dec = cybssrdfEvalInline(
        desc, 0u, net, q, cybssrdfDefaultDecodeConstants());
    return cybssrdfEvalRealTime(dec, cybssrdfReferenceMfp(q.optical));
}
```

`cybssrdfDefaultDecodeConstants()` convient à tous les modèles de `cybssrdf-bake`. Si vous modifiez les constantes de décodage dans les métadonnées du modèle, envoyez celles de `decodeConstants()` à votre shader et construisez la structure avec `cybssrdfMakeDecodeConstants(piMin, sigmaMin, deltaMax)`.

Pour le tracé de chemins, appelez `cybssrdfSamplePathTrace(dec, cybssrdfReferenceMfp(q.optical), u0, u1, u2, u3)`. Pour la variante par liaisons, utilisez `inlineBindings()` et `CynnlInlineBuffers`. Le module séparé `cybssrdf_coopvec` exige un périphérique compatible. Vérifiez `coopVecInlineActive()` avant de le choisir.

## Charger le SPIR-V externe {#external}

```sh
cmake --preset vk-noembed
cmake --build --preset vk-noembed --parallel
ctest --test-dir build/vk-noembed --output-on-failure
```

Distribuez les fichiers de `build/vk-noembed/src/vk/spirv/`. Appelez `SpirvLibrary::loadDirectory`, vérifiez le résultat puis affectez l’adresse de la bibliothèque à `VkBssrdfSessionCreateInfo::shaderSource` avant la création de la session. Gardez-la en vie pour les programmes créés à la demande. Pour l’entraînement GPU, renseignez `BakeConfig::spirvDirectory`.
