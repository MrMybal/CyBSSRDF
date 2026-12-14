---
id: bake
title: Bake a material model
description: Train from random walks, adjust the sampling budget and save a model.
section: Getting started
parent: overview
order: 2
revision: 1
---

## Make a small file {#first}

After the [CPU build](doc:build#cpu), run the command below from the repository root. The eight updates exercise the pipeline. Use a longer training run before judging image quality.

```sh
./build/cpu-release/cybssrdf-bake --backend cpu --preset tiny --material skin --steps 8 --batch 64 --output build/cpu-release/smoke.cybssrdf
```

Read the selected device, loss and saved path in the terminal. With 64 examples per step and 32 paths per example, this run traces 16,384 paths. [Load the file in C++](doc:cpu#example).

## Adjust the training budget {#options}

| Option | Default | Effect |
| --- | --- | --- |
| `--backend` | `auto` | Attempts GPU when compiled in, then falls back to CPU. Force `cpu` or `gpu` for comparisons. |
| `--preset` | `balanced` | Hidden layers are `tiny` 2 × 16, `balanced` 2 × 32 or `ultra` 3 × 48. |
| `--material` | `universal` | Train across materials or select `skin`, `wax`, `marble`, `jade` or `leaf`. |
| `--steps` | 400 | Number of optimizer updates |
| `--batch` | 4096 | Examples per update |
| `--walks` | 32 | Random paths per example. Raising it reduces target noise at additional cost. |
| `--lr` | 0.003 | Adam learning rate |
| `--seed` | 42 | Seed for repeating a run on the same backend |
| `--device` | empty | Match part of the Vulkan device name |
| `--output` or `-o` | `model.cybssrdf` | Write to a path in an existing writable directory |

## Train with Vulkan {#gpu}

```sh
./build/vk-release/cybssrdf-bake --backend gpu --preset balanced --material skin --steps 400 --batch 4096 --walks 32 --output skin.cybssrdf
```

This requests 52,428,800 paths. Use `--device` to select a GPU on a multi-adapter system. For CPU training, change both the executable directory and the backend. A smaller batch lowers working memory. Check the effect on convergence before reducing the number of steps.

## Train inside an application {#api}

Include `<cybssrdf/bake/baker.hpp>` and pass a `BakeConfig` to `bakeModel`. On success, `BakeResult` contains `model` and `stats`. Inspect `stats.usedBackend` and `stats.finalBreakdown` to separate a device fallback from a training problem. Use `saveModelToFile` from `<cybssrdf/core/serializer.hpp>` and check its returned status.
