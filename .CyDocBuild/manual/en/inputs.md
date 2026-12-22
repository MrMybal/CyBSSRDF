---
id: inputs
title: Connect a surface to the renderer
description: Set physical units and choose between filtering and path sampling.
section: Integration
order: 3
revision: 2
---

## Describe the exit point {#query}

Include `<cybssrdf/core/features.hpp>`. Build a `LocalSurfaceQuery` at the point where light leaves the object. Supply an orthonormal frame aligned with principal curvature directions to `makeSurfaceQuery`, or fill the local fields directly.

| Field | Convention |
| --- | --- |
| `optical` | RGB diffuse albedo, anisotropy, RGB mean free path and index of refraction. Preset distances use centimetres unless you ask for another unit. |
| `geom.kappa1`, `geom.kappa2` | Signed principal curvatures along tangent and bitangent in reciprocal length. A sphere uses +1/r. |
| `geom.thickness` | Distance to the opposite face along the inward normal |
| `geom.thicknessAvg` | Mean distance over a small cone around that direction |
| `viewLocal` | Unit outgoing direction in tangent, bitangent, normal order |

All the lengths of a query share one unit and curvatures use its inverse. Results do not depend on the choice, but a preset in one unit with a thickness in another scales the scattering radius by their ratio. Presets use **centimetres** by default: a 2 mm slab is `0.2`. If your engine uses metres, ask for the preset in metres with `getMaterialPreset(preset, kMeterUnits)`, or `cybssrdfGetMaterialPreset(preset, CYBSSRDF_METER_UNITS)` in Slang. Any other unit is given as its number in one metre. Call `packFeatures(q)` to obtain the 16 floats for [GPU inference](doc:vulkan#session). The reference length is the largest RGB mean free path.

## Filter lighting in real time {#filter}

`evalRealTime` returns two radii and shifts in world units. Filter incident light over those footprints, multiply each result by its corresponding `lobe0WeightRgb` or `lobe1WeightRgb`, and add the two. These weights already sum to `frontReflectance`. Use `backlitTransmittance` for light from behind. Visibility, lighting and conversion of radii to pixels belong to the renderer.

## Sample a path {#sampling}

Pass four independent uniform values in [0, 1) to `samplePathTrace`. Offset the surface point along the tangent and bitangent by `tangentOffsetWorld` and probe the geometry. Use `sampleBacklit` to select the branch and account for `backlitSelectProb` in your estimator.

`pdfWorld` is a density per unit **tangent-plane area**. Convert it to the measure used by your other sampling strategies before combining them. `frontTransmittance` already includes the division by the spatial density. Dividing again biases the result. See the [CPU example](doc:cpu#example) or [Slang integration](doc:vulkan#inline).
