# Mesures de CyBSSRDF

Ces mesures accompagnent la scène initiale de CyBSSRDF 0.1.0 sous Vulkan 1.4, avec des tampons DEVICE_LOCAL et des modèles Universal entraînés sur le GPU pendant 600 étapes. Le chronométrage utilise quatre échantillons par pixel en gros plan. La comparaison d’images utilise 512 échantillons pour la marche aléatoire, 32 pour Burley et le mode 1, et un pour le mode 2. Les temps dépendent de la charge et du pilote. Le [manuel](../Documentation/Documentation.html#/fr/compare/run) explique comment reproduire la comparaison.

## Précision par rapport à la marche aléatoire de référence à 16 rebonds (512 échantillons par pixel) (`640×360`)

| Méthode | Scène entière · PSNR | Scène entière · RelMSE | Zone mince à contre-jour · PSNR | Zone mince à contre-jour · RelMSE |
|--------|----------------:|------------------:|-----------------------:|-------------------------:|
| Christensen-Burley analytique (dipôle) | 13.13 dB | 1.6251 | 12.28 dB | 0.5237 |
| **CyBSSRDF Tiny (2×16) — Mode 1** | **18.66 dB (+5.53 dB)** | **0.2157 (divisée par 7.5)** | **18.76 dB (+6.48 dB)** | **0.2702 (divisée par 1.94)** |
| **CyBSSRDF Balanced (2×32) — Mode 1** | **18.99 dB (+5.86 dB)** | **0.1951 (divisée par 8.3)** | **18.81 dB (+6.53 dB)** | **0.2979** |
| **CyBSSRDF Balanced (2×32) — Mode 2** | **18.91 dB (+5.78 dB)** | **0.1993 (divisée par 8.2)** | **18.61 dB (+6.33 dB)** | **0.3128** |
| **CyBSSRDF Ultra (3×48) — Mode 1** | **19.18 dB (+6.05 dB)** | **0.1874 (divisée par 8.7)** | **18.70 dB (+6.42 dB)** | **0.3109** |

## Temps GPU par image — NVIDIA GeForce RTX 3090 (CoopVec + CoopMat + DP4a + BDA)

Débit d’entraînement de **73.6 – 93.7 M marches/s** (~0.85–1.07s pour 78,6 M de marches en 600 étapes).

| Méthode / Préréglage × moteur | 1080p (`1920×1080`) | Accélération sur la référence | 1440p (`2560×1440`) | Accélération sur la référence |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Marche à 16 rebonds (référence) | 3.520 ms | 1.00× | 5.324 ms | 1.00× |
| Burley analytique (dipôle) | 0.256 ms | 13.74× | 0.254 ms | 20.94× |
| **CyBSSRDF Tiny × CoopVec (Inline M2)** | **0.331 ms** | **10.63×** | **0.780 ms** | **6.83×** |
| **CyBSSRDF Tiny × CoopVec (Inline M1)** | **0.406 ms** | **8.66×** | **0.902 ms** | **5.90×** |
| **CyBSSRDF Balanced × CoopVec (Inline M2)** | **0.517 ms** | **6.81×** | **0.842 ms** | **6.32×** |
| **CyBSSRDF Balanced × CoopVec (Inline M1)** | **0.591 ms** | **5.96×** | **0.966 ms** | **5.51×** |
| CyBSSRDF Tiny × CoopMat (Batch+M1) | 1.160 ms | 3.04× | 2.420 ms | 2.20× |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 1.693 ms | 2.08× | 3.466 ms | 1.54× |
| CyBSSRDF Balanced × CoopMat (Batch+M1) | 2.030 ms | 1.73× | 3.251 ms | 1.64× |
| CyBSSRDF Balanced × DP4a (Batch+M1) | 2.798 ms | 1.26× | 4.130 ms | 1.29× |
| CyBSSRDF Tiny × FP16 (Inline M1) | 2.847 ms | 1.24× | 5.014 ms | 1.06× |
| CyBSSRDF Ultra × CoopMat (Batch+M1) | 3.693 ms | 0.95× | 6.653 ms | 0.80× |

## Temps GPU par image — AMD Radeon(TM) Graphics (GPU intégré, CoopMat + DP4a + BDA)

Débit d’entraînement de **9.4 – 11.0 M marches/s** (3.5× le débit du CPU).

| Méthode / Préréglage × moteur | 1080p (`1920×1080`) | Accélération sur la référence | 1440p (`2560×1440`) | Accélération sur la référence |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Marche à 16 rebonds (référence) | 140.234 ms | 1.00× | 248.600 ms | 1.00× |
| Burley analytique (dipôle) | 8.903 ms | 15.75× | 15.777 ms | 15.76× |
| **CyBSSRDF Tiny × CoopMat (Batch+M1)** | **79.203 ms** | **1.77×** | **139.498 ms** | **1.78×** |
| **CyBSSRDF Balanced × CoopMat (Batch+M1)** | **114.960 ms** | **1.22×** | **228.576 ms** | **1.09×** |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 121.184 ms | 1.16× | 241.327 ms | 1.03× |
| CyBSSRDF Tiny × FP16 (Inline M2) | 124.303 ms | 1.13× | 220.110 ms | 1.13× |

## Mesures numériques et physiques

- **Intégrale de la densité du mélange 2D** — `1.000000` (tolérance `±1e-3`)
- **Intégrale radiale de Burley** — `0.829999` contre `rho = 0.830000`
- **Gradient analytique et différences finies centrées** — `maxRelErr = 8.75e-4` (perte totale), `2.45e-3` (pénalité énergétique active)
- **GPU et CPU `dL/dOutput` · écart** — `maxAbsErr = 2.98e-8`
- **Inférence CPU et GPU · écart** — FP16 / Inline BDA / Inline Buffers `0.00029`, CoopVec / CoopMat `0.00064` (RTX 3090) / `0.00169` (AMD), DP4a `0.01172`
- **Conservation en enceinte blanche** — `max(R + T_back) <= 0.995 < 1.0` pour les modes neuronaux 1 et 2, Burley et la marche aléatoire
