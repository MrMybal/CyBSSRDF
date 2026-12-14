# CyBSSRDF 0.1.0

[English](VERSION.md) · [README](README.fr.md) · [Manuel](Documentation/Documentation.html#/fr/overview)

Cette version est distribuée sous forme de sources. Le projet ne précise aucun statut Alpha, Bêta ou Stable.

## Contenu

- Un moteur CPU en C++20 avec échantillonnage de trajets à deux lobes, poids de filtrage temps réel et référence de Christensen–Burley.
- Un entraînement CPU et GPU en option par marches aléatoires volumiques avec CyNNL 0.4.0. La fonction de perte combine log-vraisemblance négative spatiale, erreurs chromatiques relatives et pénalité énergétique.
- L’inférence par lot avec Vulkan, l’évaluation dans un shader Slang et le choix entre SPIR-V intégré ou externe.
- Des fichiers de modèle au format 1 avec métadonnées, poids et contrôles CRC32. Le format, la bibliothèque et le générateur du manuel ont leurs propres versions.

## Limites à prendre en compte

- Le moteur de rendu fournit l’épaisseur, la courbure, la visibilité et l’éclairage. Les cinq formes de calibration approchent la géométrie locale. Vérifiez la qualité sur vos propres modèles.
- La scène du banc d’essai Vulkan exige les adresses de tampons sur le périphérique. Les vecteurs et matrices coopératifs dépendent du matériel, des fonctions activées et de la forme du réseau. Vérifiez le mode retenu avant toute comparaison de performances.
- Avec `recordEvalInline` et `outputDecoded=true`, les 16 flottants ne contiennent que les fractions rouge et bleue du lobe large. Pour récupérer les trois canaux, demandez les sorties brutes et décodez-les séparément.
- Aucun modèle entraîné ni exécutable précompilé n’est fourni. [Entraînez un modèle](Documentation/Documentation.html#/fr/bake/first) avant l’évaluation neuronale.

Utilisez [GitHub Issues](https://github.com/MrMybal/CyBSSRDF/issues) pour signaler un problème. Précisez le préréglage, le mode de calcul, les versions concernées et un exemple minimal reproductible.
