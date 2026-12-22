# Mesures de CyBSSRDF

Ces mesures ont été prises le 22 décembre 2026 sur la scène de CyBSSRDF 0.1.0, avec la marche aléatoire corrigée décrite dans [VERSION.fr.md](../VERSION.fr.md), sous Vulkan 1.4, avec des tampons DEVICE_LOCAL et des modèles Universal entraînés sur le GPU pendant 600 étapes. Le chronométrage utilise quatre échantillons par pixel en gros plan. La comparaison d’images utilise 512 échantillons pour la marche aléatoire, 32 pour Burley et le mode 1, et un pour le mode 2. Les temps dépendent de la charge et du pilote. Le [manuel](../Documentation/Documentation.html#/fr/compare/run) explique comment reproduire la comparaison.

Les chiffres publiés avant cette date ne sont pas comparables : leur référence s’arrêtait après 16 rebonds et perdait de la lumière, et les réseaux apprenaient eux aussi sur des marches qui en perdaient.

## Précision par rapport à la marche aléatoire de référence (512 échantillons par pixel) (`640×360`)

| Méthode | Scène entière · PSNR | Scène entière · RelMSE | Zone mince à contre-jour · PSNR | Zone mince à contre-jour · RelMSE |
|--------|----------------:|------------------:|-----------------------:|-------------------------:|
| Christensen-Burley analytique (dipôle) | 21.12 dB | 0.0642 | 11.55 dB | 0.4117 |
| **CyBSSRDF Tiny (2×16) — Mode 1** | **29.13 dB (+8.01 dB)** | **0.0209 (divisée par 3.1)** | **31.62 dB (+20.07 dB)** | **0.0249 (divisée par 16.5)** |
| **CyBSSRDF Balanced (2×32) — Mode 1** | **30.54 dB (+9.42 dB)** | **0.0166 (divisée par 3.9)** | **30.86 dB (+19.31 dB)** | **0.0333 (divisée par 12.4)** |
| **CyBSSRDF Balanced (2×32) — Mode 2** | **30.51 dB (+9.39 dB)** | **0.0162 (divisée par 4.0)** | **29.40 dB (+17.85 dB)** | **0.0358 (divisée par 11.5)** |
| **CyBSSRDF Ultra (3×48) — Mode 1** | **30.60 dB (+9.48 dB)** | **0.0169 (divisée par 3.8)** | **31.79 dB (+20.24 dB)** | **0.0317 (divisée par 13.0)** |

## Temps GPU par image — NVIDIA GeForce RTX 3090 (CoopVec + CoopMat + DP4a + BDA)

Débit d’entraînement de **8.9 – 13.1 M marches/s** (6.0 – 8.8 s pour 78,6 M de marches en 600 étapes, selon le préréglage). Arrêtée à 16 rebonds, la marche aléatoire prendrait 3.2 ms en 1080p au lieu de 53.2 ms, avec une image plus sombre.

| Méthode / Préréglage × moteur | 1080p (`1920×1080`) | Accélération sur la référence | 1440p (`2560×1440`) | Accélération sur la référence |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Marche aléatoire (référence) | 53.152 ms | 1.00× | 100.374 ms | 1.00× |
| Burley analytique (dipôle) | 0.181 ms | 293.66× | 0.258 ms | 389.05× |
| **CyBSSRDF Tiny × CoopVec (Inline M2)** | **0.382 ms** | **139.14×** | **0.793 ms** | **126.58×** |
| **CyBSSRDF Tiny × CoopVec (Inline M1)** | **0.466 ms** | **114.06×** | **0.664 ms** | **151.17×** |
| **CyBSSRDF Balanced × CoopVec (Inline M2)** | **0.519 ms** | **102.41×** | **1.406 ms** | **71.39×** |
| **CyBSSRDF Balanced × CoopVec (Inline M1)** | **0.591 ms** | **89.94×** | **0.973 ms** | **103.16×** |
| CyBSSRDF Tiny × CoopMat (Batch+M1) | 1.328 ms | 40.02× | 3.746 ms | 26.79× |
| CyBSSRDF Balanced × CoopMat (Batch+M1) | 1.684 ms | 31.56× | 3.047 ms | 32.94× |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 2.268 ms | 23.44× | 2.507 ms | 40.04× |
| CyBSSRDF Balanced × DP4a (Batch+M1) | 2.406 ms | 22.09× | 4.876 ms | 20.59× |
| CyBSSRDF Ultra × CoopMat (Batch+M1) | 2.953 ms | 18.00× | 5.860 ms | 17.13× |
| CyBSSRDF Tiny × FP16 (Inline M1) | 3.540 ms | 15.01× | 4.476 ms | 22.42× |

## Temps GPU par image — AMD Radeon(TM) Graphics (GPU intégré, CoopMat + DP4a + BDA)

Débit d’entraînement de **2.4 – 2.5 M marches/s**. Arrêtée à 16 rebonds, la marche aléatoire prendrait 134.3 ms en 1080p au lieu de 1841.9 ms.

| Méthode / Préréglage × moteur | 1080p (`1920×1080`) | Accélération sur la référence | 1440p (`2560×1440`) | Accélération sur la référence |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Marche aléatoire (référence) | 1841.878 ms | 1.00× | 3263.233 ms | 1.00× |
| Burley analytique (dipôle) | 9.095 ms | 202.52× | 18.203 ms | 179.27× |
| **CyBSSRDF Tiny × CoopMat (Batch+M1)** | **89.918 ms** | **20.48×** | **164.581 ms** | **19.83×** |
| **CyBSSRDF Balanced × CoopMat (Batch+M1)** | **125.557 ms** | **14.67×** | **246.293 ms** | **13.25×** |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 141.248 ms | 13.04× | 254.990 ms | 12.80× |
| CyBSSRDF Tiny × FP16 (Inline M2) | 125.117 ms | 14.72× | 220.666 ms | 14.79× |

## Mesures numériques et physiques

- **Intégrale de la densité du mélange 2D** — `1.000000` (tolérance `±1e-3`)
- **Intégrale radiale de Burley** — `0.829999` contre `rho = 0.830000`
- **Gradient analytique et différences finies centrées** — `maxRelErr = 8.75e-4` (perte totale), `2.45e-3` (pénalité énergétique active)
- **GPU et CPU `dL/dOutput` · écart** — `maxAbsErr = 2.98e-8`
- **Inférence CPU et GPU · écart** — FP16 / Inline BDA / Inline Buffers `0.00028`, CoopVec / CoopMat `0.00062` (RTX 3090) / `0.00164` (AMD), DP4a `0.01132`
- **Conservation en enceinte blanche** — `max(R + T_back) < 1.0` pour les modes neuronaux 1 et 2 et Burley
- **Marche aléatoire sans absorption** — Fresnel + lumière réfléchie + lumière transmise vaut 1 à `0.0012` près sur le GPU, à `0.0008` près sur le CPU avec des canaux égaux, et à `0.012` près avec un libre parcours différent par canal (bruit d’échantillonnage)
