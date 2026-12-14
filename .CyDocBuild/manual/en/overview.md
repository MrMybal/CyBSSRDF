---
id: overview
title: How light travels through a surface
description: Choose a way to estimate scattering in skin, wax, marble, jade or a leaf.
section: Getting started
order: 0
revision: 1
---

## Start with the scene {#scene}

Light entering a translucent material can leave at a different point. A bidirectional surface scattering reflectance distribution function (BSSRDF) describes this transport. Look at the light passing through the thin shape in the middle, then at the shadow side of the solid sphere.

```image
{"id":"scene","src":"assets/renders/cybssrdf_pt.png","alt":"Skin sphere on the left, tapered sheet in the centre and wax cylinder on the right, lit from behind","controls":"minimal"}
```

CyBSSRDF trains a small neural network on volumetric random walks. At render time it takes optical properties, thickness, curvature and view direction. Your renderer supplies the geometry and lighting. [Compare the same view](doc:compare#reference) against a random walk.

## Pick a workflow {#workflow}

| Goal | Start here | Output |
| --- | --- | --- |
| Try a model without a GPU | [Build the CPU tools](doc:build#cpu) and [bake skin](doc:bake#first) | A portable `.cybssrdf` file |
| Filter light in a raster pass | [Evaluate a query](doc:cpu#example) | RGB weights, radii, offsets and backlighting |
| Sample a path through a surface | [Use the path sampler](doc:inputs#sampling) | Tangent offset, probability density and branch information |
| Integrate Vulkan | [Record commands](doc:vulkan#session) | Batch or inline inference |

For a baseline without training, create a [Burley session](doc:cpu#baseline). For unexpected brightness or missing shaders, use the [troubleshooting guide](doc:help).
