# CyBSSRDF benchmark data

These measurements accompany the original CyBSSRDF 0.1.0 scene. They use Vulkan 1.4, DEVICE_LOCAL buffers and Universal models trained for 600 steps on the GPU. The timed close-up uses four samples per pixel. The separate image comparison uses 512 samples for the random walk, 32 for Burley and Mode 1, and one for Mode 2. Timing varies with workload and driver. The [manual](../Documentation/Documentation.html#/en/compare/run) explains how to run a new comparison.

## Visual Accuracy vs 16-Bounce Random-Walk (512 SPP) Ground Truth (`640×360`)

| Method | Full Scene PSNR | Full Scene RelMSE | Thin Backlit Zone PSNR | Thin Backlit Zone RelMSE |
|--------|----------------:|------------------:|-----------------------:|-------------------------:|
| Analytical Christensen-Burley (dipole) | 13.13 dB | 1.6251 | 12.28 dB | 0.5237 |
| **CyBSSRDF Tiny (2×16) — Mode 1** | **18.66 dB (+5.53 dB)** | **0.2157 (7.5× lower)** | **18.76 dB (+6.48 dB)** | **0.2702 (1.94× lower)** |
| **CyBSSRDF Balanced (2×32) — Mode 1** | **18.99 dB (+5.86 dB)** | **0.1951 (8.3× lower)** | **18.81 dB (+6.53 dB)** | **0.2979** |
| **CyBSSRDF Balanced (2×32) — Mode 2** | **18.91 dB (+5.78 dB)** | **0.1993 (8.2× lower)** | **18.61 dB (+6.33 dB)** | **0.3128** |
| **CyBSSRDF Ultra (3×48) — Mode 1** | **19.18 dB (+6.05 dB)** | **0.1874 (8.7× lower)** | **18.70 dB (+6.42 dB)** | **0.3109** |

## GPU Frame Time — NVIDIA GeForce RTX 3090 (CoopVec + CoopMat + DP4a + BDA)

Baker throughput reached **73.6 – 93.7 M Random-Walks/s** (~0.85–1.07s for 78.6M walks / 600 steps).

| Method / Preset × Backend | 1080p (`1920×1080`) | Speedup vs RW | 1440p (`2560×1440`) | Speedup vs RW |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Random-Walk 16-bounce (GT) | 3.520 ms | 1.00× | 5.324 ms | 1.00× |
| Analytical Burley (dipole) | 0.256 ms | 13.74× | 0.254 ms | 20.94× |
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

## GPU Frame Time — AMD Radeon(TM) Graphics (Integrated iGPU, CoopMat + DP4a + BDA)

Baker throughput reached **9.4 – 11.0 M Random-Walks/s** (3.5× faster than CPU).

| Method / Preset × Backend | 1080p (`1920×1080`) | Speedup vs RW | 1440p (`2560×1440`) | Speedup vs RW |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Random-Walk 16-bounce (GT) | 140.234 ms | 1.00× | 248.600 ms | 1.00× |
| Analytical Burley (dipole) | 8.903 ms | 15.75× | 15.777 ms | 15.76× |
| **CyBSSRDF Tiny × CoopMat (Batch+M1)** | **79.203 ms** | **1.77×** | **139.498 ms** | **1.78×** |
| **CyBSSRDF Balanced × CoopMat (Batch+M1)** | **114.960 ms** | **1.22×** | **228.576 ms** | **1.09×** |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 121.184 ms | 1.16× | 241.327 ms | 1.03× |
| CyBSSRDF Tiny × FP16 (Inline M2) | 124.303 ms | 1.13× | 220.110 ms | 1.13× |

## Numerical & Physical Verification Summary

- **2D Mixture PDF Integral** — `1.000000` (tolerance `±1e-3`)
- **Burley Radial Integral** — `0.829999` vs `rho = 0.830000`
- **Analytical vs Central Finite-Diff Gradient** — `maxRelErr = 8.75e-4` (full loss), `2.45e-3` (energy penalty active)
- **GPU vs CPU `dL/dOutput` Parity** — `maxAbsErr = 2.98e-8`
- **CPU vs GPU Inference Parity** — FP16 / Inline BDA / Inline Buffers `0.00029`, CoopVec / CoopMat `0.00064` (RTX 3090) / `0.00169` (AMD), DP4a `0.01172`
- **White Furnace Conservation** — `max(R + T_back) <= 0.995 < 1.0` across neural Mode 1, Mode 2, Analytical Burley, and Random-Walk
