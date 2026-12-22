# CyBSSRDF benchmark data

These measurements were taken on 22 December 2026 on the CyBSSRDF 0.1.0 scene, with the corrected random walk described in [VERSION.md](../VERSION.md). They use Vulkan 1.4, DEVICE_LOCAL buffers and Universal models trained for 600 steps on the GPU. The timed close-up uses four samples per pixel. The separate image comparison uses 512 samples for the random walk, 32 for Burley and Mode 1, and one for Mode 2. Timing varies with workload and driver. The [manual](../Documentation/Documentation.html#/en/compare/run) explains how to run a new comparison.

Figures published before this date are not comparable: their reference stopped after 16 bounces and lost light, and the networks learned from walks that lost light too.

## Visual Accuracy vs Random-Walk (512 SPP) Ground Truth (`640×360`)

| Method | Full Scene PSNR | Full Scene RelMSE | Thin Backlit Zone PSNR | Thin Backlit Zone RelMSE |
|--------|----------------:|------------------:|-----------------------:|-------------------------:|
| Analytical Christensen-Burley (dipole) | 21.12 dB | 0.0642 | 11.55 dB | 0.4117 |
| **CyBSSRDF Tiny (2×16) — Mode 1** | **29.13 dB (+8.01 dB)** | **0.0209 (3.1× lower)** | **31.62 dB (+20.07 dB)** | **0.0249 (16.5× lower)** |
| **CyBSSRDF Balanced (2×32) — Mode 1** | **30.54 dB (+9.42 dB)** | **0.0166 (3.9× lower)** | **30.86 dB (+19.31 dB)** | **0.0333 (12.4× lower)** |
| **CyBSSRDF Balanced (2×32) — Mode 2** | **30.51 dB (+9.39 dB)** | **0.0162 (4.0× lower)** | **29.40 dB (+17.85 dB)** | **0.0358 (11.5× lower)** |
| **CyBSSRDF Ultra (3×48) — Mode 1** | **30.60 dB (+9.48 dB)** | **0.0169 (3.8× lower)** | **31.79 dB (+20.24 dB)** | **0.0317 (13.0× lower)** |

## GPU Frame Time — NVIDIA GeForce RTX 3090 (CoopVec + CoopMat + DP4a + BDA)

Baker throughput reached **8.9 – 13.1 M Random-Walks/s** (6.0 – 8.8 s for 78.6M walks / 600 steps, depending on the preset). Cut at 16 bounces, the random walk would take 3.2 ms at 1080p instead of 53.2 ms, with a darker image.

| Method / Preset × Backend | 1080p (`1920×1080`) | Speedup vs RW | 1440p (`2560×1440`) | Speedup vs RW |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Random-Walk (GT) | 53.152 ms | 1.00× | 100.374 ms | 1.00× |
| Analytical Burley (dipole) | 0.181 ms | 293.66× | 0.258 ms | 389.05× |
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

## GPU Frame Time — AMD Radeon(TM) Graphics (Integrated iGPU, CoopMat + DP4a + BDA)

Baker throughput reached **2.4 – 2.5 M Random-Walks/s**. Cut at 16 bounces, the random walk would take 134.3 ms at 1080p instead of 1841.9 ms.

| Method / Preset × Backend | 1080p (`1920×1080`) | Speedup vs RW | 1440p (`2560×1440`) | Speedup vs RW |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Random-Walk (GT) | 1841.878 ms | 1.00× | 3263.233 ms | 1.00× |
| Analytical Burley (dipole) | 9.095 ms | 202.52× | 18.203 ms | 179.27× |
| **CyBSSRDF Tiny × CoopMat (Batch+M1)** | **89.918 ms** | **20.48×** | **164.581 ms** | **19.83×** |
| **CyBSSRDF Balanced × CoopMat (Batch+M1)** | **125.557 ms** | **14.67×** | **246.293 ms** | **13.25×** |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 141.248 ms | 13.04× | 254.990 ms | 12.80× |
| CyBSSRDF Tiny × FP16 (Inline M2) | 125.117 ms | 14.72× | 220.666 ms | 14.79× |

## Numerical & Physical Verification Summary

- **2D Mixture PDF Integral** — `1.000000` (tolerance `±1e-3`)
- **Burley Radial Integral** — `0.829999` vs `rho = 0.830000`
- **Analytical vs Central Finite-Diff Gradient** — `maxRelErr = 8.75e-4` (full loss), `2.45e-3` (energy penalty active)
- **GPU vs CPU `dL/dOutput` Parity** — `maxAbsErr = 2.98e-8`
- **CPU vs GPU Inference Parity** — FP16 / Inline BDA / Inline Buffers `0.00028`, CoopVec / CoopMat `0.00062` (RTX 3090) / `0.00164` (AMD), DP4a `0.01132`
- **White Furnace Conservation** — `max(R + T_back) < 1.0` for neural Mode 1, Mode 2 and Analytical Burley
- **Random Walk Without Absorption** — Fresnel + reflected + transmitted light is within `0.0012` of 1 on the GPU, within `0.0008` on the CPU with equal channels, and within `0.012` with a different mean free path per channel (sampling noise)
