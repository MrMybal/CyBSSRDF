---
id: cpu
title: Load and query a model in C++
description: Read a model, evaluate a thin slab and switch to the analytical baseline.
section: Integration
parent: inputs
order: 4
revision: 2
---

## Evaluate a 2 mm slab {#example}

Link this program to [cybssrdf::core](doc:build#link). Pass the path of a [baked skin model](doc:bake#first) as its only argument. It prints the three transmission coefficients for a normal view of a flat slab.

```cpp
#include <cybssrdf/core/serializer.hpp>
#include <cybssrdf/core/session_cpu.hpp>
#include <cstdio>

int main(int argc, char** argv) {
    using namespace cybssrdf;
    if (argc != 2) return 2;
    auto model = loadModelFromFile(argv[1]);
    if (!model.ok()) {
        std::fprintf(stderr, "%s\n", model.status().message.c_str());
        return 1;
    }
    auto session = CpuBssrdfSession::create(&model.value());
    if (!session.ok()) return 1;
    LocalSurfaceQuery q{};
    q.optical = getMaterialPreset(MaterialPreset::HumanSkin);
    q.geom = {0.0f, 0.0f, 0.2f, 0.2f}; // centimetres, like the preset
    q.viewLocal = {0.0f, 0.0f, 1.0f};
    auto result = session.value().evalRealTime(q);
    if (!result.ok()) return 1;
    auto t = result.value().backlitTransmittance;
    std::printf("T_rgb = %.4f %.4f %.4f\n", t.x, t.y, t.z);
    return 0;
}
```

The session borrows the model. Keep it alive and at a stable address until you destroy the session. For many queries, allocate one result per input and call `evalRealTimeBatch` or `evalDecodedBatch`. Check each `Status` before reading the output. Use a separate workspace through a separate session for concurrent evaluations.

## Use Burley without a model {#baseline}

```cpp
cybssrdf::CpuBssrdfSessionCreateInfo info{};
info.backend = cybssrdf::Backend::AnalyticalBurley;
auto baseline = cybssrdf::CpuBssrdfSession::create(nullptr, info);
```

Evaluate the same queries and [compare the two methods](doc:compare#burley). Only a neural CPU session accepts `evalRawOutputsBatch`. For that call, allocate 16 input floats and 16 output floats per sample and respect the configured `maxBatchSize`.

## Store the model {#format}

Use `serializeModel` and `deserializeModel` for memory buffers. Format 1 contains a 64-byte header, 96 bytes of metadata and a CyNNL network. CRC32 covers the first 44 header bytes and the payload separately. Use `loadModelFromFile` to check a file before replacing a live model. Keep the old session active if loading fails.
