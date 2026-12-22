# CyBSSRDF Architecture & Technical Specification

## 1. CMake Directory Tree

```text
CyBSSRDF/
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE                                  # MIT
├── README.md
├── .github/workflows/ci.yml                 # Headless CPU CI (-DCYBSSRDF_ENABLE_VULKAN=OFF)
├── docs/
│   └── ARCHITECTURE.md                      # This specification
├── include/cybssrdf/
│   ├── core/
│   │   ├── types.hpp                        # Math Vec3/Vec2, Status/Result aliases, ModelPreset, Backend
│   │   ├── optical.hpp                      # OpticalParams, 5 MaterialPresets, Chiang albedo mapping, Fresnel
│   │   ├── geometry.hpp                     # Analytic calibration shapes & exact ray-boundary intersection
│   │   ├── features.hpp                     # 16-float dimensionless LocalSurfaceQuery encoder
│   │   ├── lobes.hpp                        # 2-lobe elliptic tangent mixture: decode, PDF, sampling, Mode 1 & Mode 2
│   │   ├── burley.hpp                       # Christensen-Burley Normalized Diffusion analytical fallback
│   │   ├── random_walk.hpp                  # Exact volumetric Random-Walk simulator (CPU)
│   │   ├── loss.hpp                         # NLL + relative error (front/back/far) + energy conservation + grad check
│   │   ├── model.hpp                        # BssrdfModel (metadata + cynnl::CpuNetwork), preset NetworkConfig
│   │   ├── serializer.hpp                   # .cybssrdf versioned binary format with IEEE CRC32
│   │   ├── session_cpu.hpp                  # CpuBssrdfSession (Mode 1, Mode 2, AnalyticalBurley)
│   │   └── scene.hpp                        # Backlit validation scene (skin sphere + thin ear wedge + wax cylinder)
│   ├── bake/
│   │   └── baker.hpp                        # BakeConfig, BakeStats, bakeCpu(), bakeGpu(), bakeModel()
│   └── vk/
│       ├── shader_source.hpp                # IShaderBinarySource, SpirvLibrary (CYBSSRDF_EMBED_SPIRV=OFF)
│       ├── session_vk.hpp                   # VkBssrdfSession (cynnlEvalInline BDA/buffers, Modes 1 & 2, StagingRange)
│       └── random_walk_vk.hpp               # GPU Random-Walk generator + GPU split forward/backward loss kernel
├── shaders/
│   ├── public/
│   │   ├── cybssrdf.slang                   # Feature pack, decode, Mode 1/2, Burley, cynnlEvalInline
│   │   └── cybssrdf_coopvec.slang           # Cooperative vector variant
│   ├── shared/
│   │   └── training_ranges.h                # Ranges of the random training queries, for C++ and Slang
│   └── kernels/
│       ├── random_walk_gen.slang            # GPU volumetric Random-Walk training dataset generator
│       ├── bssrdf_loss_grad.slang           # GPU NLL + relative error + energy penalty dL/dOutput pass
│       ├── bssrdf_eval_inline.slang         # Inline evaluation kernel (FP16 & CoopVec via BDA / buffers)
│       └── bssrdf_render_scene.slang        # GPU backlit scene renderer (Random-Walk GT vs Burley vs CyBSSRDF)
├── src/
│   ├── core/                                # cybssrdf_core (ALIAS cybssrdf::core, 0 Vulkan)
│   ├── bake/                                # cybssrdf_bake (ALIAS cybssrdf::bake) + cli_main.cpp (cybssrdf-bake)
│   └── vk/                                  # cybssrdf_vk (ALIAS cybssrdf::vk, Vulkan 1.3/1.4 + Slang)
├── tests/
│   ├── test_cpu.cpp                         # cybssrdf-tests-cpu (Headless CI)
│   └── test_vulkan.cpp                      # cybssrdf-tests-vulkan (RTX 3090 & AMD Radeon)
└── bench/
    └── bench_cybssrdf.cpp                   # cybssrdf-bench (1080p/1440p timings + .ppm dumps)
```

## 2. Local Shape-Adaptive Descriptor (`kFeatureDim = 16`)

At exit point $\mathbf{x}_o$ with unit normal $\mathbf{n}_o$, orthonormal tangent frame $(\mathbf{t}_o, \mathbf{b}_o, \mathbf{n}_o)$ aligned with principal curvature directions $(\kappa_1, \kappa_2)$, view direction $\boldsymbol{\omega}_o$, and reference scale $d_{\mathrm{ref}} = \max(\ell_{\mathrm{mfp},r}, \ell_{\mathrm{mfp},g}, \ell_{\mathrm{mfp},b})$:

| Index | Name | Formula | Domain |
|------:|------|---------|--------|
| 0..2 | `rho` | $\rho_r, \rho_g, \rho_b$ | $[0, 1]$ |
| 3..5 | `mfpNorm` | $\ell_{\mathrm{mfp},c} / d_{\mathrm{ref}}$ | $(0, 1]$ |
| 6 | `g` | Henyey-Greenstein phase anisotropy | $[-0.95, 0.95]$ |
| 7 | `etaNorm` | $\mathrm{clamp}(\eta - 1.0, 0, 1)$ | $[0, 1]$ |
| 8 | `k1Norm` | $\tanh(\kappa_1 \cdot d_{\mathrm{ref}})$ | $(-1, 1)$ |
| 9 | `k2Norm` | $\tanh(\kappa_2 \cdot d_{\mathrm{ref}})$ | $(-1, 1)$ |
| 10 | `meanCurvNorm` | $\tanh(\frac{1}{2}(\kappa_1 + \kappa_2) \cdot d_{\mathrm{ref}})$ | $(-1, 1)$ |
| 11 | `thickNorm` | $d_{\mathrm{thick}} / (d_{\mathrm{thick}} + d_{\mathrm{ref}})$ | $[0, 1]$ |
| 12 | `thickAvgNorm` | $d_{\mathrm{thick,avg}} / (d_{\mathrm{thick,avg}} + d_{\mathrm{ref}})$ | $[0, 1]$ |
| 13 | `cosThetaO` | $\mathrm{clamp}(\mathbf{n}_o \cdot \boldsymbol{\omega}_o, 0, 1)$ | $[0, 1]$ |
| 14 | `omegaOt` | $\mathbf{t}_o \cdot \boldsymbol{\omega}_o$ | $[-1, 1]$ |
| 15 | `omegaOb` | $\mathbf{b}_o \cdot \boldsymbol{\omega}_o$ | $[-1, 1]$ |

## 3. Unified 16-Float Network Output & Energy Conservation

CyNNL MLP presets (`Identity(16)` encoding, `SiLU` hidden activation, linear output head):
- **Tiny**: `2 × 16` (CoopVec, CoopMat, DP4a, FP16)
- **Balanced**: `2 × 32` (CoopVec, CoopMat, DP4a, FP16)
- **Ultra**: `3 × 48` (CoopMat, DP4a, FP16; inline `cynnlEvalInline` auto-falls back to FP16 when CoopVec is not ready for width 48)

Raw output vector $\mathbf{z} \in \mathbb{R}^{16}$ decodes analytically into:
- `z[0]`: $\pi_0 = 0.05 + 0.90\,\sigma(z_0)$, $\pi_1 = 1 - \pi_0$
- `z[1..3]`: Lobe 0 $(\sigma_{0,x}, \sigma_{0,y}, \delta_0)$ with $\sigma = 0.05 + \mathrm{softplus}(z)$, $\delta = 2\tanh(z)$
- `z[4..6]`: Lobe 1 $(\sigma_{1,x}, \sigma_{1,y}, \delta_1)$
- `z[7..9]`: Front diffuse scattering reflectance $R_c = \sigma(z_{7+c}) \in (0, 1)$
- `z[10..12]`: Backlit transmittance $T_{\mathrm{back},c} = (1 - R_c)\,\sigma(z_{10+c}) \in (0, 1 - R_c)$
- `z[13..15]`: Per-channel broad-lobe fraction $w_{\mathrm{far},c} = \sigma(z_{13+c}) \in (0, 1)$

By construction: $R_c + T_{\mathrm{back},c} < 1.0$ for all channels and inputs, enforcing strict white-furnace energy conservation.

## 4. Exact Volumetric Random-Walk Reference Simulator

Calibrated analytical geometry library:
1. **Semi-infinite flat slab** ($z \le 0$, $\kappa_1 = \kappa_2 = 0$, $d_{\mathrm{thick}} = \infty$)
2. **Thin parallel slab** ($-h \le z \le 0$, $\kappa_1 = \kappa_2 = 0$, $d_{\mathrm{thick}} = h$)
3. **Sphere** (radius $R$, $\kappa_1 = \kappa_2 = 1/R$, $d_{\mathrm{thick}} = 2R$)
4. **Thin wedge / ear / finger proxy** (front $z=0$, sloped back $z = -(h_0 + x \tan\alpha)$)
5. **Cylinder** (radius $R$ along $y$, $\kappa_1 = 1/R$, $\kappa_2 = 0$, $d_{\mathrm{thick}} = 2R$)

Transport physics:
- Similarity-mapped single-scattering albedo $\alpha_c(\rho_c, g)$ (Chiang et al. 2016)
- Hero-wavelength exponential free-flight sampling with spectral MIS across RGB
- Exact Henyey-Greenstein phase function $p_{\mathrm{HG}}(\cos\theta; g)$
- Exact dielectric Fresnel refraction and Total Internal Reflection (TIR) at every boundary hit
- Unbiased Russian roulette + front/back exit classification

## 5. `.cybssrdf` Binary File Specification (Version 1)

Little-endian, 64-byte header + 96-byte metadata + embedded `.cynnl` payload:
- `CybssrdfFileHeader` (64 bytes): magic `"CYBSSRDF"`, `formatVersion = 1`, `flags`, `preset`, `materialKind`, `metadataSize`, `cynnlBlobSize`, `totalFileSize`, `payloadCrc32` (IEEE 802.3 over metadata + `.cynnl` blob), `headerCrc32` (over bytes `[0..44)`), `reserved[16] == 0`.
- `CybssrdfMetadata` (96 bytes): dimensions, decode constants, training metrics, reference `OpticalParams`, and their length unit `unitsPerMeter` (0 in older files, read as metres).
- Embedded `.cynnl` byte stream produced by `cynnl::serializeNetwork()`.
