---
id: help
title: Troubleshoot a build or render
description: Diagnose missing dependencies, unexpected CPU use and model loading errors.
section: Evaluation
parent: compare
order: 7
revision: 1
---

## CMake cannot resolve CyNNL {#configure}

Check that `CYNNL_DIR` contains the top-level CyNNL `CMakeLists.txt` and points to [the expected revision](doc:build#source). Configure in a fresh build directory after changing compilers. If only `slangc` is missing, set `CYNNL_SLANGC_PATH` or start with `cpu-release`.

## The baker runs on CPU {#backend}

An automatic run may retry on CPU after a GPU error. Run the `vk-release` executable with `--backend gpu` to see that error. Check the device name filter and driver, then read the device name printed at the end of the run. For a missing SPIR-V program, check the [external files](doc:vulkan#external) or rebuild with embedding.

## A file fails to load {#file}

Read `status().message`. A CRC mismatch indicates different bytes from those stored by the writer. Copy the file again or rebake it. An unsupported format needs a compatible reader. Keep the original file until a replacement loads successfully.

## The surface is too bright or dark {#lighting}

Begin with a flat slab and a normal view from the [C++ example](doc:cpu#example). Check thickness against the material's mean free path. Then check the frame orientation and curvature signs. When combining lobes, avoid applying front reflectance twice. For paths, check the [sampling density and branch probability](doc:inputs#sampling).
