# CyBSSRDF 0.1.0

[Français](VERSION.fr.md) · [README](README.md) · [Manual](Documentation/Documentation.html#/en/overview)

This version is distributed as source. The project has no declared Alpha, Beta or Stable designation.

## What is included

- A C++20 CPU runtime with a two-lobe path sampler, real-time filter weights and a Christensen–Burley baseline.
- CPU and optional GPU training on volumetric random walks with CyNNL 0.4.0, using spatial negative log-likelihood, relative colour losses and an energy penalty.
- Vulkan batch inference, inline Slang evaluation and a choice of embedded or external SPIR-V.
- Version 1 model files with metadata, network weights and CRC32 checks. File format, library and manual generator versions are independent.

## Limits to consider

- The renderer supplies thickness, curvature, visibility and lighting. The five calibration shapes approximate local geometry. Check quality on your own models.
- The Vulkan benchmark scene requires buffer device addresses. Cooperative vector and matrix paths depend on hardware, enabled device features and network shape. Check the selected backend before comparing performance.
- With `recordEvalInline` and `outputDecoded=true`, the 16-float layout stores red and blue far-lobe fractions only. To recover all three channels, request raw outputs and decode them separately.
- No trained model or prebuilt application is included. [Bake a model](Documentation/Documentation.html#/en/bake/first) before neural evaluation.

For individual reports, use [GitHub Issues](https://github.com/MrMybal/CyBSSRDF/issues). Include the preset, backend, relevant version numbers and a minimal reproducer.
