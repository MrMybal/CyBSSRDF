# CyBSSRDF 0.1.0

[English](VERSION.md) · [README](README.fr.md) · [Manuel](Documentation/Documentation.html#/fr/overview)

Cette version est distribuée sous forme de sources. Le projet ne précise aucun statut Alpha, Bêta ou Stable.

## Contenu

- Un moteur CPU en C++20 avec échantillonnage de trajets à deux lobes, poids de filtrage temps réel et référence de Christensen–Burley.
- Un entraînement CPU et GPU en option par marches aléatoires volumiques avec CyNNL 0.4.0. La fonction de perte combine log-vraisemblance négative spatiale, erreurs chromatiques relatives et pénalité énergétique.
- L’inférence par lot avec Vulkan, l’évaluation dans un shader Slang et le choix entre SPIR-V intégré ou externe.
- Des fichiers de modèle au format 1 avec métadonnées, poids et contrôles CRC32. Le format, la bibliothèque et le générateur du manuel ont leurs propres versions.

## Changements depuis la 0.1.0

Ces changements sont dans les sources, sans numéro de version pour l’instant. Le format des fichiers de modèle reste le format 1.

- **Résultats : la marche aléatoire de référence ne perd plus de lumière (B1).** La marche tuait au moins 5 % des trajets à chaque rebond, coupait à 4 les poids qui les compensent, s’arrêtait après 64 rebonds et bornait à 0,995 chaque cible d’entraînement bruitée. La lumière rouge réfléchie par la peau valait 0,20 au lieu de 0,64. La marche CPU et les deux shaders rejoignent maintenant la solution exacte de Chandrasekhar et une marche analogue. **Les modèles entraînés avant ce changement sont trop sombres et doivent être réentraînés.** `RandomWalkConfig::maxBounces` et `SceneRenderParams::maxRwBounces` valent 4096 par défaut et ne servent plus que de sécurité. Les valeurs de `BssrdfTrainTarget` peuvent dépasser 1 quand peu de marches sont moyennées. L’entraînement sur GPU est environ dix fois plus lent qu’avec la marche tronquée et règle le nombre de pas par envoi sur la durée mesurée.
- **Contrôle d’énergie de la marche de référence (A1).** Un albédo diffus de 1 signifie maintenant aucune absorption : `diffuseAlbedoToSingleScatter` renvoie exactement 1 au lieu de 0,9989, sur CPU et dans Slang. Les matériaux sous 1 ne changent pas. Les tests vérifient que la lumière de Fresnel, réfléchie et transmise totalise alors 1 sur CPU et sur GPU, Lavapipe compris.
- **Les réseaux non pris en charge sont refusés (B2).** `BssrdfModel::fromNetwork`, `deserializeModel` et `VkBssrdfSession::create` renvoient maintenant une erreur pour une largeur cachée autre que 16, 32 ou 48 et pour tout encodage autre qu’Identity. Avec un tel réseau, les shaders écrivaient au-delà de leurs tableaux de 48 valeurs. Les trois préréglages ne changent pas. Nouvelle fonction : `validateBssrdfNetwork`.

## Limites à prendre en compte

- Le moteur de rendu fournit l’épaisseur, la courbure, la visibilité et l’éclairage. Les cinq formes de calibration approchent la géométrie locale. Vérifiez la qualité sur vos propres modèles.
- La scène du banc d’essai Vulkan exige les adresses de tampons sur le périphérique. Les vecteurs et matrices coopératifs dépendent du matériel, des fonctions activées et de la forme du réseau. Vérifiez le mode retenu avant toute comparaison de performances.
- Avec `recordEvalInline` et `outputDecoded=true`, les 16 flottants ne contiennent que les fractions rouge et bleue du lobe large. Pour récupérer les trois canaux, demandez les sorties brutes et décodez-les séparément.
- Aucun modèle entraîné ni exécutable précompilé n’est fourni. [Entraînez un modèle](Documentation/Documentation.html#/fr/bake/first) avant l’évaluation neuronale.

Utilisez [GitHub Issues](https://github.com/MrMybal/CyBSSRDF/issues) pour signaler un problème. Précisez le préréglage, le mode de calcul, les versions concernées et un exemple minimal reproductible.
