---
id: compare
title: Compare the rendered images
description: Read the backlit scene, performance numbers and error map together.
section: Evaluation
order: 6
revision: 3
---

## Reproduce the comparison {#run}

From the [Vulkan build](doc:build#gpu), run the benchmark on a device with buffer device addresses.

```sh
./build/vk-release/cybssrdf-bench --dump-images build/manual-renders --spp 4 --dump-width 640
```

The benchmark trains Universal networks for 600 steps by default. `--spp 4` sets samples per pixel for the timing pass at 1080p and 1440p. The separate quality pass below uses fixed sampling counts and writes five PPM files. Use `--device` to select a GPU and `--skip-ultra` to omit the widest model.

## Random walk and Balanced {#reference}

Move the divider across the sphere to compare the reference with the neural result. The reference follows each walk until it leaves the material, with 512 samples per pixel. Balanced uses path sampling at 32 samples per pixel. The largest differences are on the wax cylinder and on the far edge of the floor. On the cylinder, the scene lights all the transmitted light from a single exit point, which is too bright on a curved back.

```image
{"id":"reference","src":"assets/renders/gt_random_walk.png","compare":"assets/renders/cybssrdf_pt.png","labels":["Random walk","Balanced · Mode 1"],"alt":"Reference and learned transport on the same three objects","controls":"minimal"}
```

## What changes with Burley {#burley}

Compare the central wedge and the edge of the wax cylinder. The analytical approximation gives the wedge a pink tint. In the neural image the backlight fills more of its silhouette.

```image
{"id":"baseline","src":"assets/renders/burley_dipole.png","compare":"assets/renders/cybssrdf_pt.png","labels":["Burley","Balanced · Mode 1"],"alt":"Analytical and neural results under identical lighting","controls":"minimal"}
```

## Read the error map {#error}

Blue indicates small differences. Yellow highlights larger deviations. The map averages absolute channel errors divided by the absolute reference value plus 0.05, then applies a scale of 2.5 and clamps the result. It includes sampling noise. For the same scene, higher PSNR and lower relative mean squared error indicate a closer match. Compare the backlit region separately from the whole image.

```image
{"id":"error","src":"assets/renders/error_vs_gt.png","alt":"False colours show the largest differences on the objects and floor","controls":"minimal"}
```

## Inspect thin geometry {#closeup}

This closer view uses the Balanced model. Follow the left-to-right change in thickness on the central wedge. Compare timing results only at matching resolution, sampling budget, backend and model size.

```image
{"id":"detail","src":"assets/renders/cybssrdf_backlit_ear.png","alt":"Close view of the thin wedge with parts of the sphere and cylinder at its sides","controls":"minimal"}
```
