---
id: vulkan
title: Integrate Vulkan and Slang
description: Upload weights, select a backend and supply external shader binaries.
section: Integration
parent: inputs
order: 5
revision: 2
---

## Prepare a session {#session}

Include `<cybssrdf/vk/session_vk.hpp>` and link `cybssrdf::vk`. The host owns the Vulkan device, queue and synchronization.

1. Pass a CyNNL `VkContext` or `ExternalVkContext`, the model and a `VkBssrdfSessionCreateInfo` to `cybssrdf::vk::VkBssrdfSession::create`. Check the returned result. Keep the device alive until all dependent resources are released.
2. Reserve `uploadStagingBytes()` in a caller-owned `StagingRange` and call `recordUploadWeights`. Submit the commands and keep the staging memory intact until the upload completes. Tools can call `uploadWeightsSync` with a queue and command pool.
3. Pack [16 floats per query](doc:inputs#query). Supply input and output buffer slices and the sample count to `recordInferBatch`. Allocate 16 output floats per sample. Synchronize before consuming the results. Check `activeInferBackend()`, which depends on the device and network shape.

Batch inference can use FP16, DP4a, cooperative matrices or cooperative vectors. `recordEvalInline` can use buffer device addresses (BDA) or buffer bindings. Leave `outputDecoded` false to preserve all raw outputs for a later decode. Set it to true to receive the decoded parameters, in the order given beside `recordEvalInline` in `session_vk.hpp`. The weight of the second lobe is one minus that of the first.

## Evaluate inside a shader {#inline}

Add both public Slang module directories to the import path. For BDA, check `bdaInlineActive()` and `inlineAddresses()`, then bind the descriptor from `inlineDescBuffer()`. Supply geometry and view in `q` before calling this helper.

```hlsl
import cynnl;
import cybssrdf;

CyBssrdfRealTimeResult shadeSkin(
    CynnlInlineEvalDesc desc, CynnlInlineAddresses net,
    CyBssrdfSurfaceQuery q)
{
    q.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_SKIN); // centimetres
    CyBssrdfDecodedParams dec = cybssrdfEvalInline(
        desc, 0u, net, q, cybssrdfDefaultDecodeConstants());
    return cybssrdfEvalRealTime(dec, cybssrdfReferenceMfp(q.optical));
}
```

`cybssrdfDefaultDecodeConstants()` suits every model from `cybssrdf-bake`. If you change the decode constants in the model metadata, send those of `decodeConstants()` to your shader and build the structure with `cybssrdfMakeDecodeConstants(piMin, sigmaMin, deltaMax)`.

For the path mode, use `cybssrdfSamplePathTrace(dec, cybssrdfReferenceMfp(q.optical), u0, u1, u2, u3)`. For a binding-based variant use `inlineBindings()` and `CynnlInlineBuffers`. The separate `cybssrdf_coopvec` module requires device support. Check `coopVecInlineActive()` before choosing it.

## Load external SPIR-V {#external}

```sh
cmake --preset vk-noembed
cmake --build --preset vk-noembed --parallel
ctest --test-dir build/vk-noembed --output-on-failure
```

Distribute the files from `build/vk-noembed/src/vk/spirv/`. Call `SpirvLibrary::loadDirectory`, check the result, and assign the library address to `VkBssrdfSessionCreateInfo::shaderSource` before session creation. Keep it alive for lazily created programs. For GPU baking, set `BakeConfig::spirvDirectory`.
