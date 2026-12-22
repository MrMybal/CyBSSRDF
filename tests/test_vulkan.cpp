// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/bake/baker.hpp"
#include "cybssrdf/core/features.hpp"
#include "cybssrdf/core/geometry.hpp"
#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/loss.hpp"
#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/random_walk.hpp"
#include "cybssrdf/core/scene.hpp"
#include "cybssrdf/core/session_cpu.hpp"
#include "cybssrdf/vk/random_walk_vk.hpp"
#include "cybssrdf/vk/session_vk.hpp"
#include "cybssrdf/vk/shader_source.hpp"

#include "cynnl/core/parity.hpp"
#include "cynnl/core/thread_pool.hpp"
#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

using cybssrdf::Status;

int gFailures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++gFailures;                                                                   \
        }                                                                                  \
    } while (false)

// 1. Test SpirvLibrary + ExternalVkContext non-owning creation (works even with CYBSSRDF_EMBED_SPIRV=OFF)
void testSpirvLibraryAndExternalContext(cynnl::vk::HeadlessHost& host,
                                        cybssrdf::vk::SpirvLibrary& spirvLib) {
    std::printf("[TEST-VK] SpirvLibrary & ExternalVkContext (embeddedSpirv=%d)...\n",
                cybssrdf::vk::hasEmbeddedSpirv() ? 1 : 0);
    auto loadRes = spirvLib.loadDirectory(CYBSSRDF_SPIRV_BUILD_DIR, /*requireAll=*/true);
    CHECK(loadRes.ok(), "SpirvLibrary::loadDirectory(requireAll=true) succeeded");
    if (loadRes.ok()) {
        std::printf("  Loaded %u SPIR-V programs from %s\n", loadRes.value(), CYBSSRDF_SPIRV_BUILD_DIR);
        CHECK(loadRes.value() == static_cast<uint32_t>(cybssrdf::vk::spirvPrograms().size()),
              "Loaded every program listed in programs.inc");
    }

    auto mRes = cybssrdf::BssrdfModel::create(cybssrdf::ModelPreset::Tiny, cybssrdf::MaterialPreset::HumanSkin, 7ull);
    CHECK(mRes.ok(), "Model create ok");
    cybssrdf::vk::VkBssrdfSessionCreateInfo sinfo{};
    sinfo.backend = cybssrdf::Backend::GpuFp16;
    sinfo.shaderSource = &spirvLib;
    auto sessRes = cybssrdf::vk::VkBssrdfSession::create(host.externalContext(), mRes.value(), sinfo);
    CHECK(sessRes.ok(), "VkBssrdfSession::create(ExternalVkContext + SpirvLibrary) succeeded");

    // The validation scene is of no use to an engine: its programs are only requested, and built, to draw it
    struct RecordingSource final : cybssrdf::vk::IShaderBinarySource {
        const cybssrdf::vk::SpirvLibrary& library;
        mutable uint32_t sceneRequests = 0u;
        explicit RecordingSource(const cybssrdf::vk::SpirvLibrary& lib) : library(lib) {}
        std::span<const uint32_t> spirv(std::string_view name) const override {
            sceneRequests += name.starts_with("render_scene") ? 1u : 0u;
            return library.spirv(name);
        }
    } source{spirvLib};
    auto lazyInfo = sinfo;
    lazyInfo.shaderSource = &source;
    auto lazy = cybssrdf::vk::VkBssrdfSession::create(host.externalContext(), mRes.value(), lazyInfo);
    CHECK(lazy.ok() && source.sceneRequests == 0u, "a session does not build the pipelines of the validation scene");

    // model.network() is writable: a session must still refuse a network its inline shaders would overrun
    cynnl::NetworkConfig wide = cybssrdf::makePresetNetworkConfig(cybssrdf::ModelPreset::Balanced);
    wide.mlp.hiddenWidth = 64u;
    mRes.value().network() = cynnl::CpuNetwork::create(wide).value();
    auto wideRes = cybssrdf::vk::VkBssrdfSession::create(host.externalContext(), mRes.value(), sinfo);
    CHECK(!wideRes.ok(), "VkBssrdfSession::create refuses a 64-wide network");
}

// 2. Test CPU vs GPU parity across FP16, DP4a, CoopMat, CoopVec (batch AND cynnlEvalInline BDA + buffers)
void testCpuGpuParity(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] CPU vs GPU parity (FP16, DP4a, CoopMat, CoopVec, cynnlEvalInline BDA & Buffers)...\n");
    const auto& ctx = host.ctx();
    const auto& caps = ctx.capabilities();

    // Create a Balanced (2x32) model (compatible with FP16, DP4a, CoopMat, AND CoopVec!)
    auto mRes = cybssrdf::BssrdfModel::create(cybssrdf::ModelPreset::Balanced, cybssrdf::MaterialPreset::Universal, 2026ull);
    CHECK(mRes.ok(), "Balanced model created");
    auto& model = mRes.value();

    constexpr uint32_t kSamples = 512u;
    std::vector<float> features(static_cast<size_t>(kSamples) * cybssrdf::kFeatureDim);
    uint64_t rng = 0x123456789abcdef0ull;
    for (uint32_t i = 0u; i < kSamples; ++i) {
        cybssrdf::OpticalParams opt{};
        cybssrdf::GeometryParams geom{};
        cybssrdf::Vec3 view{};
        cybssrdf::sampleTrainingQuery(cybssrdf::MaterialPreset::Universal, rng, opt, geom, view);
        cybssrdf::LocalSurfaceQuery q{opt, cybssrdf::describeGeometry(geom), view};
        cybssrdf::packFeatures(q, std::span<float, cybssrdf::kFeatureDim>(
            features.data() + static_cast<size_t>(i) * cybssrdf::kFeatureDim, cybssrdf::kFeatureDim));
    }

    // CPU FP32 reference
    std::vector<float> cpuRaw(static_cast<size_t>(kSamples) * cybssrdf::kOutputDim);
    auto cpuSess = cybssrdf::CpuBssrdfSession::create(&model, {cybssrdf::Backend::NeuralCpu, kSamples}).value();
    CHECK(cpuSess.evalRawOutputsBatch(features, cpuRaw, kSamples).ok(), "CPU reference eval succeeded");

    const VkDeviceSize inBytes = features.size() * sizeof(float);
    const VkDeviceSize outBytes = cpuRaw.size() * sizeof(float);
    auto inBuf = cynnl::vk::GpuBuffer::create(
        ctx, inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto outBuf = cynnl::vk::GpuBuffer::create(
        ctx, outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    CHECK(inBuf.uploadHost(features.data(), inBytes).ok(), "upload features");

    const std::array<cybssrdf::Backend, 4> backends = {
        cybssrdf::Backend::GpuFp16,
        cybssrdf::Backend::GpuDp4a,
        cybssrdf::Backend::GpuCoopMat,
        cybssrdf::Backend::GpuCoopVec
    };

    std::vector<float> gpuRaw(cpuRaw.size());

    for (auto b : backends) {
        if (b == cybssrdf::Backend::GpuDp4a && !caps.supportsDp4a) {
            std::printf("  [skip] %s (not supported on device)\n", cybssrdf::backendName(b));
            continue;
        }
        if (b == cybssrdf::Backend::GpuCoopMat && !caps.canUseCoopMat16x16x16) {
            std::printf("  [skip] %s (not supported on device)\n", cybssrdf::backendName(b));
            continue;
        }
        if (b == cybssrdf::Backend::GpuCoopVec && !caps.supportsCoopVec) {
            std::printf("  [skip] %s (not supported on device)\n", cybssrdf::backendName(b));
            continue;
        }

        cybssrdf::vk::VkBssrdfSessionCreateInfo info{};
        info.backend = b;
        info.maxInferBatchSize = kSamples;
        info.shaderSource = shaderSrc;
        auto sessRes = cybssrdf::vk::VkBssrdfSession::create(ctx, model, info);
        CHECK(sessRes.ok(), "VkBssrdfSession::create succeeded");
        if (!sessRes.ok()) continue;
        auto& sess = sessRes.value();

        // Upload weights via StagingRange
        const uint64_t upBytes = sess.uploadStagingBytes();
        auto upBuf = cynnl::vk::GpuBuffer::create(
            ctx, upBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        void* mapped = nullptr;
        CHECK(ctx.table().vkMapMemory(ctx.device(), upBuf.memory(), 0, upBytes, 0, &mapped) == VK_SUCCESS, "map staging");
        cynnl::vk::StagingRange sr{upBuf.slice(), mapped};
        Status recSt = Status::success();
        auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
            recSt = sess.recordUploadWeights(cmd, model, sr);
            if (!recSt.ok()) return;
            ctx.barrierAllComputeTransfer(cmd);
            recSt = sess.recordInferBatch(cmd, inBuf.slice(), outBuf.slice(), kSamples);
            if (!recSt.ok()) return;
            ctx.barrierToHost(cmd);
        });
        ctx.table().vkUnmapMemory(ctx.device(), upBuf.memory());
        CHECK(subSt.ok() && recSt.ok(), "batch infer submitted ok");
        CHECK(outBuf.downloadHost(gpuRaw.data(), outBytes).ok(), "download batch out");

        float maxErr = 0.0f;
        for (size_t i = 0u; i < cpuRaw.size(); ++i) {
            maxErr = std::max(maxErr, std::abs(gpuRaw[i] - cpuRaw[i]));
        }
        const float tol = (b == cybssrdf::Backend::GpuDp4a) ? 0.08f : 0.01f;
        std::printf("  batch  %-8s (active=%-8s): maxAbsErr=%.5f (tol=%.3f)\n",
                    cybssrdf::backendName(b),
                    cynnl::executionBackendName(sess.activeInferBackend()),
                    maxErr, tol);
        CHECK(maxErr <= tol, "batch CPU vs GPU parity within tolerance");

        // Test cynnlEvalInline (both BDA CynnlInlineAddresses and bound CynnlInlineBuffers)
        if (b == cybssrdf::Backend::GpuFp16 || b == cybssrdf::Backend::GpuCoopVec) {
            const bool preferCv = (b == cybssrdf::Backend::GpuCoopVec);
            for (int pathMode = 0; pathMode < 2; ++pathMode) {
                const bool useBda = (pathMode == 0);
                if (useBda && !sess.bdaInlineActive()) continue;
                Status inSt = Status::success();
                auto subIn = host.submitAndWait([&](VkCommandBuffer cmd) {
                    inSt = sess.recordEvalInline(cmd, inBuf.slice(), outBuf.slice(), kSamples,
                                                 useBda, /*outputDecoded=*/false, preferCv);
                    ctx.barrierToHost(cmd);
                });
                CHECK(subIn.ok() && inSt.ok(), "inline eval ok");
                CHECK(outBuf.downloadHost(gpuRaw.data(), outBytes).ok(), "download inline out");
                float maxInErr = 0.0f;
                for (size_t i = 0u; i < cpuRaw.size(); ++i) {
                    maxInErr = std::max(maxInErr, std::abs(gpuRaw[i] - cpuRaw[i]));
                }
                std::printf("  inline %-8s (%s): maxAbsErr=%.5f\n",
                            cybssrdf::backendName(b), useBda ? "BDA    " : "Buffers", maxInErr);
                CHECK(maxInErr <= 0.01f, "cynnlEvalInline CPU vs GPU parity <= 0.01");
            }
        }
    }
}

// The decode constants come from the model file: the GPU must decode with them, as the CPU does
void testDecodeConstantsGpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] Decoding with the constants of the model...\n");
    using namespace cybssrdf;
    const auto& ctx = host.ctx();
    auto model = BssrdfModel::create(ModelPreset::Balanced, MaterialPreset::Universal, 2026ull).value();
    vk::VkBssrdfSessionCreateInfo info{};
    info.backend = Backend::NeuralAuto; // also prepares CoopVec where it exists
    info.shaderSource = shaderSrc;
    auto sess = vk::VkBssrdfSession::create(ctx, model, info).value(); // created with the default constants

    constexpr uint32_t kSamples = 256u;
    std::vector<LocalSurfaceQuery> queries(kSamples);
    std::vector<float> features(static_cast<size_t>(kSamples) * kFeatureDim);
    uint64_t rng = 0xB6ull;
    for (uint32_t i = 0u; i < kSamples; ++i) {
        GeometryParams geom{};
        sampleTrainingQuery(MaterialPreset::Universal, rng, queries[i].optical, geom, queries[i].viewLocal);
        queries[i].geom = describeGeometry(geom);
        const auto f = packFeatures(queries[i]);
        std::copy(f.begin(), f.end(), features.begin() + static_cast<size_t>(i) * kFeatureDim);
    }
    SceneRenderParams rp{};
    rp.width = 96u;
    rp.height = 54u;
    rp.spp = 64u;
    const size_t nPix = static_cast<size_t>(rp.width) * rp.height;
    auto makeBuffer = [&](VkDeviceSize bytes) {
        return cynnl::vk::GpuBuffer::create(
            ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    };
    auto inBuf = makeBuffer(features.size() * sizeof(float));
    auto outBuf = makeBuffer(features.size() * sizeof(float));
    auto imgBuf = makeBuffer(nPix * 3u * sizeof(float));
    auto maskBuf = makeBuffer(nPix * sizeof(uint32_t));
    CHECK(inBuf.uploadHost(features.data(), features.size() * sizeof(float)).ok(), "upload features");

    const DecodeConstants fromFile{0.20f, 0.40f, 3.0f, 0.995f};
    std::vector<float> defaultImage(nPix * 3u);
    for (const bool custom : {false, true}) {
        if (custom) {
            model.metadata().decode = fromFile;
        }
        // An upload can bring another model: its constants come along
        CHECK(sess.uploadWeightsSync(host.queue(), host.commandPool(), model).ok(), "upload weights");
        auto cpu = CpuBssrdfSession::create(&model).value();
        std::vector<DecodedBssrdfParams> expected(kSamples);
        CHECK(cpu.evalDecodedBatch(queries, expected).ok(), "CPU decoded evaluation");

        for (uint32_t path = 0u; path < 4u; ++path) {
            const bool useBda = (path & 1u) != 0u;
            const bool coopVec = (path & 2u) != 0u;
            if ((useBda && !sess.bdaInlineActive()) || (coopVec && !sess.coopVecInlineActive())) {
                continue;
            }
            Status st = Status::success();
            auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
                st = sess.recordEvalInline(cmd, inBuf.slice(), outBuf.slice(), kSamples, useBda, true, coopVec);
                ctx.barrierToHost(cmd);
            });
            std::vector<float> got(features.size());
            CHECK(sub.ok() && st.ok() && outBuf.downloadHost(got.data(), got.size() * sizeof(float)).ok(), "decoded eval");
            float worst = 0.0f;
            for (uint32_t i = 0u; i < kSamples; ++i) {
                const DecodedBssrdfParams& e = expected[i];
                const std::array<float, kOutputDim> want = {
                    e.lobes[0].weight, e.lobes[0].sigmaX, e.lobes[0].sigmaY, e.lobes[0].deltaX,
                    e.farLobeFraction.y, e.lobes[1].sigmaX, e.lobes[1].sigmaY, e.lobes[1].deltaX,
                    e.frontReflectance.x, e.frontReflectance.y, e.frontReflectance.z,
                    e.backlitTransmittance.x, e.backlitTransmittance.y, e.backlitTransmittance.z,
                    e.farLobeFraction.x, e.farLobeFraction.z};
                for (uint32_t o = 0u; o < kOutputDim; ++o) {
                    worst = std::max(worst, std::abs(got[static_cast<size_t>(i) * kOutputDim + o] - want[o]));
                }
            }
            std::printf("  %s constants, %-7s %-7s: largest CPU vs GPU gap %.5f\n", custom ? "custom " : "default",
                        useBda ? "address" : "buffers", coopVec ? "CoopVec" : "FP16", worst);
            CHECK(worst < 0.02f, "the GPU decodes with the constants of the model");
        }

        if (sess.bdaInlineActive()) {
            Status st = Status::success();
            auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
                st = sess.recordRenderScene(cmd, imgBuf.slice(), maskBuf.slice(), rp, 2u, {}, false);
                ctx.barrierToHost(cmd);
            });
            std::vector<float> image(nPix * 3u);
            CHECK(sub.ok() && st.ok() && imgBuf.downloadHost(image.data(), image.size() * sizeof(float)).ok(), "scene");
            if (custom) {
                double change = 0.0; // same seed: only the constants differ
                for (size_t i = 0u; i < image.size(); ++i) {
                    change += std::abs(image[i] - defaultImage[i]) / static_cast<double>(image.size());
                }
                std::printf("  custom  constants, scene: mean change from the default ones %.5f\n", change);
                CHECK(change > 1e-4, "the scene uses the constants of the model");
            }
            defaultImage = image;
        }
    }
}

// Runs the GPU reference walk on caller-supplied queries and returns one target per query.
std::vector<cybssrdf::BssrdfTrainTarget> estimateOnGpu(cynnl::vk::HeadlessHost& host,
                                                       cybssrdf::vk::VkRandomWalkGenerator& rwGen,
                                                       const std::vector<cybssrdf::vk::FixedQueryRecord>& recs,
                                                       uint32_t walks, uint64_t seed,
                                                       const cybssrdf::RandomWalkConfig& cfg = {},
                                                       std::vector<float>* outFeatures = nullptr) {
    const auto& ctx = host.ctx();
    const uint32_t count = static_cast<uint32_t>(recs.size());
    auto makeBuffer = [&](VkDeviceSize bytes) {
        return cynnl::vk::GpuBuffer::create(
            ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    };
    auto qBuf = makeBuffer(count * sizeof(cybssrdf::vk::FixedQueryRecord));
    auto fBuf = makeBuffer(static_cast<VkDeviceSize>(count) * cybssrdf::kFeatureDim * sizeof(float));
    auto tBuf = makeBuffer(count * sizeof(cybssrdf::BssrdfTrainTarget));
    CHECK(qBuf.uploadHost(recs.data(), count * sizeof(cybssrdf::vk::FixedQueryRecord)).ok(), "upload fixed queries");

    Status recSt = Status::success();
    auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = rwGen.recordEstimateFixed(cmd, qBuf.slice(), fBuf.slice(), tBuf.slice(), count, walks, seed, cfg);
        host.ctx().barrierToHost(cmd);
    });
    CHECK(subSt.ok() && recSt.ok(), "GPU fixed Random-Walk succeeded");

    std::vector<cybssrdf::BssrdfTrainTarget> targets(count);
    CHECK(tBuf.downloadHost(targets.data(), count * sizeof(cybssrdf::BssrdfTrainTarget)).ok(), "download RW targets");
    if (outFeatures != nullptr) {
        outFeatures->resize(static_cast<size_t>(count) * cybssrdf::kFeatureDim);
        CHECK(fBuf.downloadHost(outFeatures->data(), outFeatures->size() * sizeof(float)).ok(), "download RW features");
    }
    return targets;
}

// 3. GPU reference walk against the CPU one, which test_cpu.cpp checks against exact and analog solutions
void testReferenceWalkGpuCpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] GPU reference walk against the CPU one...\n");
    using namespace cybssrdf;
    auto rwGen = vk::VkRandomWalkGenerator::create(host.ctx(), shaderSrc).value();
    constexpr uint32_t kRecords = 512u; // per case, on both sides
    constexpr uint32_t kWalks = 256u;
    const MaterialPreset presets[] = {MaterialPreset::HumanSkin, MaterialPreset::CandleWax, MaterialPreset::WhiteMarble};

    std::vector<vk::FixedQueryRecord> recs;
    for (const MaterialPreset preset : presets) {
        for (uint32_t shape = 0u; shape < 5u; ++shape) {
            vk::FixedQueryRecord r{};
            r.optical = getMaterialPreset(preset);
            r.geom.shape = shape;
            r.geom.thickness = 2.0f * r.optical.referenceMfp();
            r.geom.radius = 3.0f * r.optical.referenceMfp();
            r.geom.wedgeSlope = 0.2f;
            recs.insert(recs.end(), kRecords, r);
        }
    }
    const std::vector<BssrdfTrainTarget> gpu = estimateOnGpu(host, rwGen, recs, kWalks, 4321ull);
    std::vector<BssrdfTrainTarget> cpu(recs.size());
    cynnl::parallelFor(static_cast<uint32_t>(recs.size()), [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            cpu[i] = estimateRandomWalkTarget(recs[i].optical, recs[i].geom, {0.0f, 0.0f, 1.0f}, kWalks, 31ull + i);
        }
    }, 4u);

    for (size_t k = 0u; k < recs.size() / kRecords; ++k) {
        float worst = 0.0f;
        double mean[2][6] = {};
        double var[2][6] = {};
        for (uint32_t side = 0u; side < 2u; ++side) {
            const BssrdfTrainTarget* t = (side == 0u ? cpu.data() : gpu.data()) + k * kRecords;
            for (uint32_t i = 0u; i < kRecords; ++i) {
                for (uint32_t c = 0u; c < 6u; ++c) {
                    const double x = (c < 3u) ? t[i].targetFrontRgb[c] : t[i].targetBackRgb[c - 3u];
                    mean[side][c] += x / kRecords;
                    var[side][c] += x * x / kRecords;
                }
            }
        }
        for (uint32_t c = 0u; c < 6u; ++c) {
            const double v = (var[0][c] - mean[0][c] * mean[0][c]) + (var[1][c] - mean[1][c] * mean[1][c]);
            const double err = std::sqrt(std::max(v, 0.0) / kRecords);
            worst = std::max(worst, static_cast<float>(std::abs(mean[0][c] - mean[1][c]) / (err + 2.5e-5)));
        }
        std::printf("  %-6s shape %u: R gpu=(%.4f, %.4f, %.4f) cpu=(%.4f, %.4f, %.4f) | "
                    "T gpu=(%.4f, %.4f, %.4f) cpu=(%.4f, %.4f, %.4f) | worst gap %.1f sigma\n",
                    materialPresetName(presets[k / 5u]), static_cast<uint32_t>(k % 5u),
                    mean[1][0], mean[1][1], mean[1][2], mean[0][0], mean[0][1], mean[0][2],
                    mean[1][3], mean[1][4], mean[1][5], mean[0][3], mean[0][4], mean[0][5], worst);
        CHECK(worst < 4.0f, "GPU and CPU reference walks agree within the noise");
    }
}

// Without absorption (albedo 1), all the light that enters must come out of the GPU walk too
void testReferenceWalkEnergyGpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] GPU reference walk energy without absorption...\n");
    using namespace cybssrdf;
    auto rwGen = vk::VkRandomWalkGenerator::create(host.ctx(), shaderSrc).value();
    constexpr uint32_t kRecords = 128u;
    std::vector<vk::FixedQueryRecord> recs;
    for (const float ior : {1.0f, 1.4f}) {
        for (const GeometryShape shape : {GeometryShape::ThinSlab, GeometryShape::Sphere, GeometryShape::Cylinder}) {
            vk::FixedQueryRecord r{};
            r.optical.diffuseAlbedo = {1.0f, 1.0f, 1.0f};
            r.optical.meanFreePath = {0.005f, 0.005f, 0.005f};
            r.optical.anisotropy = 0.5f;
            r.optical.ior = ior;
            r.geom.shape = static_cast<uint32_t>(shape);
            r.geom.thickness = 0.020f;
            r.geom.radius = 0.015f;
            recs.insert(recs.end(), kRecords, r);
        }
    }
    const std::vector<BssrdfTrainTarget> tgts = estimateOnGpu(host, rwGen, recs, 256u, 77ull);
    for (size_t k = 0u; k < recs.size() / kRecords; ++k) {
        const vk::FixedQueryRecord& r = recs[k * kRecords];
        double total = 0.0, squares = 0.0, exits = 0.0;
        for (size_t i = k * kRecords; i < (k + 1u) * kRecords; ++i) {
            const double x = fresnelDielectric(1.0f, r.optical.ior) + tgts[i].targetFrontRgb[0] + tgts[i].targetBackRgb[0];
            total += x / kRecords;
            squares += x * x / kRecords;
            exits += tgts[i].survivalRate / kRecords;
        }
        const double err = std::sqrt(std::max(squares - total * total, 0.0) / kRecords);
        std::printf("  ior %.1f shape %u: Fresnel + R + T = %.4f, walks out %.4f\n",
                    r.optical.ior, r.geom.shape, total, exits);
        CHECK(std::abs(total - 1.0) < 4.0 * err + 1e-3, "Fresnel + R + T = 1 without absorption on the GPU");
        if (r.optical.ior == 1.0f) {
            CHECK(exits > 0.999999, "the GPU loses no walk without absorption");
        }
    }
}

// Multiplying every length by a power of two only shifts float exponents, so the GPU walk must not change
void testReferenceWalkScaleGpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] GPU reference walk at any scale...\n");
    using namespace cybssrdf;
    auto rwGen = vk::VkRandomWalkGenerator::create(host.ctx(), shaderSrc).value();
    constexpr uint32_t kQueries = 1000u;
    auto run = [&](float s) {
        std::vector<vk::FixedQueryRecord> recs(kQueries);
        uint64_t rng = 0xB4ull;
        for (auto& r : recs) {
            Vec3 view{};
            sampleTrainingQuery(MaterialPreset::Universal, rng, r.optical, r.geom, view);
            r.optical.meanFreePath = r.optical.meanFreePath * s;
            r.geom.radius *= s;
            r.geom.thickness *= s;
            r.viewLocal[0] = view.x;
            r.viewLocal[1] = view.y;
            r.viewLocal[2] = view.z;
        }
        return estimateOnGpu(host, rwGen, recs, 64u, 77ull);
    };
    const auto reference = run(1.0f);
    for (const int exponent : {-30, -12, 12, 30}) {
        const auto scaled = run(std::ldexp(1.0f, exponent));
        uint32_t different = 0u;
        for (uint32_t i = 0u; i < kQueries; ++i) {
            different += (std::memcmp(&scaled[i], &reference[i], sizeof(BssrdfTrainTarget)) != 0) ? 1u : 0u;
        }
        std::printf("  lengths x 2^%-3d: %u of %u queries differ\n", exponent, different, kQueries);
        CHECK(different == 0u, "the GPU walk does not depend on the scale");
    }
}

// Infinite thickness or radius: the shader gives finite features and targets, those of a half-space
void testInfiniteLengthsGpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] Infinite thickness and radius on the GPU...\n");
    using namespace cybssrdf;
    auto rwGen = vk::VkRandomWalkGenerator::create(host.ctx(), shaderSrc).value();
    constexpr uint32_t kRecords = 256u;
    std::vector<vk::FixedQueryRecord> recs(5u * kRecords);
    for (size_t i = 0u; i < recs.size(); ++i) {
        recs[i].geom.shape = static_cast<uint32_t>(i / kRecords);
        recs[i].geom.thickness = std::numeric_limits<float>::infinity();
        recs[i].geom.radius = std::numeric_limits<float>::infinity();
    }
    std::vector<float> features;
    const auto targets = estimateOnGpu(host, rwGen, recs, 256u, 9ull, {}, &features);
    double flat = 0.0;
    for (uint32_t shape = 0u; shape < 5u; ++shape) {
        double front = 0.0, back = 0.0;
        uint32_t wrong = 0u;
        for (size_t i = shape * kRecords; i < (shape + 1u) * kRecords; ++i) {
            front += targets[i].targetFrontRgb[0] / kRecords;
            back += targets[i].targetBackRgb[0] / kRecords;
        }
        for (uint32_t f = 0u; f < kFeatureDim; ++f) {
            const float gap = std::abs(features[shape * kRecords * kFeatureDim + f] - features[f]);
            wrong += (gap < 1e-6f) ? 0u : 1u; // counts a NaN
        }
        flat = (shape == 0u) ? front : flat;
        std::printf("  shape %u: thickness feature %.7f, wrong features %u | R = %.4f, T = %.4f\n",
                    shape, features[shape * kRecords * kFeatureDim + 11u], wrong, front, back);
        CHECK(wrong == 0u, "infinite shapes have the features of a half-space on the GPU");
        CHECK(std::abs(front - flat) < 0.015 && back == 0.0, "infinite shapes reflect like a half-space on the GPU");
    }
}

// The CPU and GPU bakers must learn from the same materials, shapes and views: compares the distribution of each
// feature with a two-sample Kolmogorov-Smirnov test (largest gap between the two cumulative distributions)
void testTrainingQueriesGpuCpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] Training queries, GPU against CPU...\n");
    using namespace cybssrdf;
    const auto& ctx = host.ctx();
    auto rwGen = vk::VkRandomWalkGenerator::create(ctx, shaderSrc).value();
    constexpr uint32_t kQueries = 1u << 16u;
    const VkDeviceSize featureBytes = static_cast<VkDeviceSize>(kQueries) * kFeatureDim * sizeof(float);
    auto makeBuffer = [&](VkDeviceSize bytes) {
        return cynnl::vk::GpuBuffer::create(
            ctx, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    };
    auto featureBuf = makeBuffer(featureBytes);
    auto targetBuf = makeBuffer(static_cast<VkDeviceSize>(kQueries) * sizeof(BssrdfTrainTarget));
    RandomWalkConfig cfg{};
    cfg.maxBounces = 1u; // only the queries matter here

    for (const MaterialPreset material : {MaterialPreset::Universal, MaterialPreset::HumanSkin, MaterialPreset::Jade}) {
        Status st = Status::success();
        auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
            st = rwGen.recordGenerate(cmd, featureBuf.slice(), targetBuf.slice(), kQueries, 1u, material, 2026ull, cfg);
            ctx.barrierToHost(cmd);
        });
        std::vector<float> gpu(static_cast<size_t>(kQueries) * kFeatureDim);
        CHECK(sub.ok() && st.ok() && featureBuf.downloadHost(gpu.data(), featureBytes).ok(), "GPU training queries");
        std::vector<float> cpu(gpu.size());
        uint64_t rng = 0xB8ull;
        for (uint32_t i = 0u; i < kQueries; ++i) {
            LocalSurfaceQuery q{};
            GeometryParams geom{};
            sampleTrainingQuery(material, rng, q.optical, geom, q.viewLocal);
            q.geom = describeGeometry(geom);
            const auto f = packFeatures(q);
            std::copy(f.begin(), f.end(), cpu.begin() + static_cast<size_t>(i) * kFeatureDim);
        }

        float worst = 0.0f;
        uint32_t worstFeature = 0u;
        for (uint32_t f = 0u; f < kFeatureDim; ++f) {
            std::vector<float> a(kQueries), b(kQueries);
            for (uint32_t i = 0u; i < kQueries; ++i) {
                // Rounded, so that values equal up to the last bits of tanh or exp count as equal
                a[i] = std::round(cpu[static_cast<size_t>(i) * kFeatureDim + f] * 1e5f);
                b[i] = std::round(gpu[static_cast<size_t>(i) * kFeatureDim + f] * 1e5f);
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            float gap = 0.0f;
            for (uint32_t i = 0u, j = 0u; i < kQueries && j < kQueries;) {
                const float x = std::min(a[i], b[j]);
                while (i < kQueries && a[i] <= x) ++i;
                while (j < kQueries && b[j] <= x) ++j;
                gap = std::max(gap, std::abs(static_cast<float>(i) - static_cast<float>(j)) / kQueries);
            }
            if (gap > worst) {
                worst = gap;
                worstFeature = f;
            }
        }
        // Equal distributions exceed this once in a million times
        const float limit = 2.69f * std::sqrt(2.0f / kQueries);
        std::printf("  %-10s largest gap %.4f (feature %u, limit %.4f)\n", materialPresetName(material), worst,
                    worstFeature, limit);
        CHECK(worst < limit, "the CPU and the GPU draw the same training queries");
    }
}

// Dispatches recorded by the contexts created with recordingContext()
struct DispatchRecorder {
    static inline PFN_vkGetInstanceProcAddr getInstanceProc = nullptr;
    static inline PFN_vkGetDeviceProcAddr getDeviceProc = nullptr;
    static inline PFN_vkCmdDispatch dispatch = nullptr;
    static inline std::vector<std::array<uint32_t, 3>> calls;
    static inline bool execute = true;

    static VKAPI_ATTR void VKAPI_CALL hookDispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
        calls.push_back({x, y, z});
        if (execute) {
            dispatch(cmd, x, y, z);
        }
    }
    static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hookDeviceProc(VkDevice device, const char* name) {
        const auto fn = getDeviceProc(device, name);
        if (std::string_view(name) == "vkCmdDispatch") {
            dispatch = reinterpret_cast<PFN_vkCmdDispatch>(fn);
            return reinterpret_cast<PFN_vkVoidFunction>(&hookDispatch);
        }
        return fn;
    }
    static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hookInstanceProc(VkInstance instance, const char* name) {
        const auto fn = getInstanceProc(instance, name);
        if (std::string_view(name) == "vkGetDeviceProcAddr") {
            getDeviceProc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(fn);
            return reinterpret_cast<PFN_vkVoidFunction>(&hookDeviceProc);
        }
        return fn;
    }
};

// Vulkan only guarantees 65 535 workgroups per dimension, that is 4 194 240 queries for our 64-thread kernels
void testLargeBatches(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] Batches beyond the workgroup limit...\n");
    using namespace cybssrdf;
    auto ext = host.externalContext();
    DispatchRecorder::getInstanceProc = ext.getInstanceProcAddr;
    ext.getInstanceProcAddr = &DispatchRecorder::hookInstanceProc;
    const auto ctx = cynnl::vk::VkContext::create(ext).value();

    auto model = BssrdfModel::create(ModelPreset::Tiny, MaterialPreset::HumanSkin, 7ull).value();
    vk::VkBssrdfSessionCreateInfo info{};
    info.backend = Backend::GpuFp16;
    info.shaderSource = shaderSrc;
    auto sess = vk::VkBssrdfSession::create(ctx, model, info).value();
    CHECK(sess.uploadWeightsSync(host.queue(), host.commandPool(), model).ok(), "upload weights");
    auto rwGen = vk::VkRandomWalkGenerator::create(ctx, shaderSrc).value();
    auto lossGrad = vk::VkBssrdfLossGradKernel::create(ctx, shaderSrc).value();

    constexpr uint32_t kCount = 1000u; // 16 workgroups
    std::vector<vk::FixedQueryRecord> recs(kCount);
    for (uint32_t i = 0u; i < kCount; ++i) {
        recs[i].geom.shape = i % 5u;
        recs[i].geom.thickness = 0.1f + 0.001f * static_cast<float>(i);
    }
    auto makeBuffer = [&](VkDeviceSize bytesPerQuery) {
        return cynnl::vk::GpuBuffer::create(
            ctx, kCount * bytesPerQuery, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    };
    auto queries = makeBuffer(sizeof(vk::FixedQueryRecord));
    auto features = makeBuffer(kFeatureDim * sizeof(float));
    auto targets = makeBuffer(sizeof(BssrdfTrainTarget));
    auto raw = makeBuffer(kOutputDim * sizeof(float));
    auto grads = makeBuffer(kOutputDim * sizeof(float));
    auto losses = makeBuffer(4u * sizeof(float));
    CHECK(queries.uploadHost(recs.data(), recs.size() * sizeof(recs[0])).ok(), "upload queries");

    struct Kernel {
        const char* name;
        cynnl::vk::GpuBuffer* out;
        size_t floatsPerQuery;
        std::function<Status(VkCommandBuffer, uint32_t)> record;
    };
    const RandomWalkConfig cfg{};
    std::vector<Kernel> kernels = {
        {"random queries", &targets, 16u, [&](VkCommandBuffer cmd, uint32_t n) {
            return rwGen.recordGenerate(cmd, features.slice(), targets.slice(), n, 2u, MaterialPreset::Universal, 5ull, cfg);
        }},
        {"fixed queries", &targets, 16u, [&](VkCommandBuffer cmd, uint32_t n) {
            return rwGen.recordEstimateFixed(cmd, queries.slice(), features.slice(), targets.slice(), n, 2u, 5ull, cfg);
        }},
        {"inline, buffers", &raw, kOutputDim, [&](VkCommandBuffer cmd, uint32_t n) {
            return sess.recordEvalInline(cmd, features.slice(), raw.slice(), n, false, false, false);
        }},
        {"inline, addresses", &raw, kOutputDim, [&](VkCommandBuffer cmd, uint32_t n) {
            return sess.recordEvalInline(cmd, features.slice(), raw.slice(), n, true, false, false);
        }},
        {"loss gradient", &grads, kOutputDim, [&](VkCommandBuffer cmd, uint32_t n) {
            return lossGrad.recordLossAndGrad(cmd, raw.slice(), targets.slice(), grads.slice(), losses.slice(), n);
        }},
    };
    const uint32_t deviceLimit = ctx.limits().maxComputeWorkGroupCount[0];
    for (const Kernel& k : kernels) {
        auto run = [&](uint32_t count, uint32_t limitForTest, bool execute) {
            cynnl::vk::setMaxGroupCountXOverrideForTesting(limitForTest);
            DispatchRecorder::execute = execute;
            DispatchRecorder::calls.clear();
            Status st = Status::success();
            auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
                st = k.record(cmd, count);
                ctx.barrierToHost(cmd);
            });
            cynnl::vk::setMaxGroupCountXOverrideForTesting(0u);
            CHECK(sub.ok() && st.ok() && DispatchRecorder::calls.size() == 1u, "one dispatch recorded");
            std::vector<uint32_t> bits(static_cast<size_t>(kCount) * k.floatsPerQuery);
            CHECK(k.out->downloadHost(bits.data(), bits.size() * sizeof(uint32_t)).ok(), "download results");
            return bits;
        };
        const auto reference = run(kCount, 0u, true);
        // The same batch folded in rows of 3 workgroups gives the same bits
        const auto folded = run(kCount, 3u, true);
        const auto small = DispatchRecorder::calls[0];
        // A batch above the real limit, recorded without being executed
        (void)run(5'000'000u, 0u, false);
        const auto large = DispatchRecorder::calls[0];
        std::printf("  %-18s 1000 queries, 3 groups per row: %u x %u | 5 000 000 queries: %u x %u (device limit %u)\n",
                    k.name, small[0], small[1], large[0], large[1], deviceLimit);
        CHECK(small[0] <= 3u && small[0] * small[1] >= 16u, "a small batch folds into rows");
        CHECK(folded == reference, "folding does not change the results");
        CHECK(large[0] <= deviceLimit && static_cast<uint64_t>(large[0]) * large[1] >= 78125u,
              "a large batch respects the device limit and covers every query");
    }
    DispatchRecorder::execute = true;
    (void)cynnl::vk::VkContext::create(host.externalContext()); // loads the real functions again
}

// 4. The scene shader holds its own copy of the walk: its reference image must match the CPU one
void testSceneReferenceGpuCpu(cynnl::vk::HeadlessHost& host, const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] Scene reference image, GPU against CPU...\n");
    using namespace cybssrdf;
    const auto& ctx = host.ctx();
    auto model = BssrdfModel::create(ModelPreset::Tiny, MaterialPreset::HumanSkin, 7ull).value();
    vk::VkBssrdfSessionCreateInfo info{};
    info.backend = Backend::GpuFp16;
    info.shaderSource = shaderSrc;
    auto sess = vk::VkBssrdfSession::create(ctx, model, info).value();

    SceneRenderParams rp{};
    rp.width = 96u;
    rp.height = 54u;
    rp.spp = 256u;
    const size_t nPix = static_cast<size_t>(rp.width) * rp.height;
    std::vector<float> cpu(nPix * 3u), gpu(nPix * 3u);
    std::vector<uint8_t> mask(nPix);
    renderBacklitSceneCpu(rp, SceneRenderMethod::RandomWalkGt, nullptr, cpu, mask);

    auto imgBuf = cynnl::vk::GpuBuffer::create(
        ctx, gpu.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto maskBuf = cynnl::vk::GpuBuffer::create(
        ctx, nPix * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    Status recSt = Status::success();
    auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = sess.recordRenderScene(cmd, imgBuf.slice(), maskBuf.slice(), rp, 0u, {}, false);
        ctx.barrierToHost(cmd);
    });
    CHECK(sub.ok() && recSt.ok(), "GPU scene reference rendered");
    CHECK(imgBuf.downloadHost(gpu.data(), gpu.size() * sizeof(float)).ok(), "download scene reference");

    // Mean colour of the thin backlit objects, then of the rest of the image
    for (uint32_t zone = 0u; zone < 2u; ++zone) {
        double sum[2][3] = {};
        for (size_t i = 0u; i < nPix; ++i) {
            for (size_t c = 0u; c < 3u && (mask[i] != 0u) == (zone == 0u); ++c) {
                sum[0][c] += cpu[i * 3u + c];
                sum[1][c] += gpu[i * 3u + c];
            }
        }
        for (size_t c = 0u; c < 3u; ++c) {
            const double ratio = sum[1][c] / sum[0][c];
            std::printf("  %s channel %u: GPU / CPU = %.4f\n", zone == 0u ? "backlit objects" : "rest of image  ",
                        static_cast<uint32_t>(c), ratio);
            CHECK(std::abs(ratio - 1.0) < 0.01, "GPU and CPU scene references agree within 1 %");
        }
    }
}

// 5. Test GPU Random-Walk vs CPU Random-Walk statistical parity + GPU Loss/Grad exact parity
void testRandomWalkAndLossGpuParity(cynnl::vk::HeadlessHost& host,
                                    const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] GPU Random-Walk statistical parity & GPU Loss/Grad exact parity...\n");
    const auto& ctx = host.ctx();
    auto rwGen = cybssrdf::vk::VkRandomWalkGenerator::create(ctx, shaderSrc).value();
    auto lossKernel = cybssrdf::vk::VkBssrdfLossGradKernel::create(ctx, shaderSrc).value();

    // 5 fixed test cases (one per calibrated geometry shape)
    constexpr uint32_t kCount = 5u;
    constexpr uint32_t kWalks = 4096u;
    std::vector<cybssrdf::vk::FixedQueryRecord> recs(kCount);
    const auto skin = cybssrdf::getMaterialPreset(cybssrdf::MaterialPreset::HumanSkin);
    for (uint32_t i = 0u; i < kCount; ++i) {
        recs[i].optical = skin;
        recs[i].geom.shape = i;
        recs[i].geom.radius = 1.2f; // cm
        recs[i].geom.thickness = 0.20f;
        recs[i].geom.wedgeSlope = 0.18f;
        recs[i].viewLocal[0] = 0.1f;
        recs[i].viewLocal[1] = 0.0f;
        recs[i].viewLocal[2] = 0.9949874f;
    }

    auto qBuf = cynnl::vk::GpuBuffer::create(
        ctx, kCount * sizeof(cybssrdf::vk::FixedQueryRecord),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto fBuf = cynnl::vk::GpuBuffer::create(
        ctx, kCount * cybssrdf::kFeatureDim * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto tBuf = cynnl::vk::GpuBuffer::create(
        ctx, kCount * sizeof(cybssrdf::BssrdfTrainTarget),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    CHECK(qBuf.uploadHost(recs.data(), kCount * sizeof(cybssrdf::vk::FixedQueryRecord)).ok(), "upload fixed queries");

    Status recSt = Status::success();
    auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = rwGen.recordEstimateFixed(cmd, qBuf.slice(), fBuf.slice(), tBuf.slice(), kCount, kWalks, 555ull);
        ctx.barrierToHost(cmd);
    });
    CHECK(subSt.ok() && recSt.ok(), "GPU fixed Random-Walk succeeded");

    std::vector<cybssrdf::BssrdfTrainTarget> gpuTgts(kCount);
    CHECK(tBuf.downloadHost(gpuTgts.data(), kCount * sizeof(cybssrdf::BssrdfTrainTarget)).ok(), "download RW targets");

    for (uint32_t i = 0u; i < kCount; ++i) {
        const cybssrdf::Vec3 view{recs[i].viewLocal[0], recs[i].viewLocal[1], recs[i].viewLocal[2]};
        const auto cpuTgt = cybssrdf::estimateRandomWalkTarget(recs[i].optical, recs[i].geom, view, kWalks, 999ull + i);
        const float diffF = std::abs(gpuTgts[i].targetFrontRgb[0] - cpuTgt.targetFrontRgb[0]);
        const float diffB = std::abs(gpuTgts[i].targetBackRgb[0] - cpuTgt.targetBackRgb[0]);
        std::printf("  shape %u: frontR cpu=%.4f gpu=%.4f | backR cpu=%.4f gpu=%.4f\n",
                    i, cpuTgt.targetFrontRgb[0], gpuTgts[i].targetFrontRgb[0],
                    cpuTgt.targetBackRgb[0], gpuTgts[i].targetBackRgb[0]);
        CHECK(diffF < 0.04f && diffB < 0.04f, "GPU vs CPU Random-Walk statistical parity (< 0.04)");
    }

    // Exact GPU vs CPU loss + gradient parity check
    std::vector<float> rawOut(static_cast<size_t>(kCount) * cybssrdf::kOutputDim);
    for (size_t i = 0u; i < rawOut.size(); ++i) {
        rawOut[i] = -0.8f + 0.25f * static_cast<float>(i % 9u);
    }
    auto rawBuf = cynnl::vk::GpuBuffer::create(
        ctx, rawOut.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto gradBuf = cynnl::vk::GpuBuffer::create(
        ctx, rawOut.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto lossBuf = cynnl::vk::GpuBuffer::create(
        ctx, kCount * 4u * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    CHECK(rawBuf.uploadHost(rawOut.data(), rawOut.size() * sizeof(float)).ok(), "upload rawOut");

    auto subLg = host.submitAndWait([&](VkCommandBuffer cmd) {
        recSt = lossKernel.recordLossAndGrad(cmd, rawBuf.slice(), tBuf.slice(), gradBuf.slice(), lossBuf.slice(), kCount);
        ctx.barrierToHost(cmd);
    });
    CHECK(subLg.ok() && recSt.ok(), "GPU loss/grad kernel succeeded");

    std::vector<float> gpuGrads(rawOut.size()), cpuGrads(rawOut.size());
    CHECK(gradBuf.downloadHost(gpuGrads.data(), gpuGrads.size() * sizeof(float)).ok(), "download gpu grads");
    (void)cybssrdf::computeBatchLossAndGrad(rawOut, gpuTgts, cpuGrads, kCount);

    float maxGradDiff = 0.0f;
    for (size_t i = 0u; i < cpuGrads.size(); ++i) {
        maxGradDiff = std::max(maxGradDiff, std::abs(gpuGrads[i] - cpuGrads[i]));
    }
    std::printf("  GPU vs CPU dL/dOutput maxAbsErr = %.3e\n", maxGradDiff);
    CHECK(maxGradDiff < 1e-4f, "GPU vs CPU loss gradient exact parity (< 1e-4)");
}

// 6. GPU split forward/backward baking + Backlit validation scene (GT 512 SPP vs Burley vs CyBSSRDF)
void testGpuBakingAndBacklitScene(cynnl::vk::HeadlessHost& host,
                                  const cybssrdf::vk::IShaderBinarySource* shaderSrc) {
    std::printf("[TEST-VK] GPU split forward/backward baking + Backlit scene (Random-Walk 512 SPP vs Burley vs CyBSSRDF)...\n");
    const auto& ctx = host.ctx();

    // Bake a Balanced (2x32) universal model on GPU in ~1 second!
    cybssrdf::BakeConfig bcfg{};
    bcfg.backend = cybssrdf::BakeBackend::Gpu;
    bcfg.preset = cybssrdf::ModelPreset::Balanced;
    bcfg.material = cybssrdf::MaterialPreset::Universal;
    bcfg.steps = 600u;
    bcfg.batchSize = 4096u;
    bcfg.walksPerSample = 32u;
    bcfg.learningRate = 5e-3f;
    bcfg.seed = 2026ull;
    bcfg.deviceFilter = ctx.capabilities().deviceName;

    auto bakeRes = cybssrdf::bakeGpu(bcfg);
    CHECK(bakeRes.ok(), "bakeGpu succeeded");
    if (!bakeRes.ok()) return;

    const auto& bst = bakeRes.value().stats;
    std::printf("  GPU bake (%s): %.2f M walks/s (%.2fs) | loss %.4f -> %.4f (front=%.4f back=%.4f)\n",
                bst.deviceName.c_str(), bst.walksPerSecond * 1e-6, bst.elapsedSeconds,
                bst.initialLoss, bst.finalLoss, bst.finalBreakdown.frontRelL2, bst.finalBreakdown.backRelL2);
    CHECK(bst.finalLoss < bst.initialLoss * 0.40f, "GPU baker converged strongly (>60% loss drop)");

    // Over many materials and shapes, the network must return as much light as long walks, although it only
    // learned from noisy 32-walk targets
    {
        using namespace cybssrdf;
        constexpr uint32_t kQueries = 2048u;
        std::vector<vk::FixedQueryRecord> recs(kQueries);
        std::vector<LocalSurfaceQuery> queries(kQueries);
        uint64_t rng = 0xB1A5ull;
        for (uint32_t i = 0u; i < kQueries; ++i) {
            auto& q = queries[i];
            sampleTrainingQuery(MaterialPreset::Universal, rng, q.optical, recs[i].geom, q.viewLocal);
            q.geom = describeGeometry(recs[i].geom);
            recs[i].optical = q.optical;
            for (uint32_t c = 0u; c < 3u; ++c) recs[i].viewLocal[c] = q.viewLocal[c];
        }
        auto rwGen = vk::VkRandomWalkGenerator::create(ctx, shaderSrc).value();
        const auto walk = estimateOnGpu(host, rwGen, recs, 1024u, 99ull);
        std::vector<DecodedBssrdfParams> learned(kQueries);
        auto cpuSession = CpuBssrdfSession::create(&bakeRes.value().model).value();
        CHECK(cpuSession.evalDecodedBatch(queries, learned).ok(), "evaluate the baked model");
        double walkR = 0.0, walkT = 0.0, netR = 0.0, netT = 0.0;
        for (uint32_t i = 0u; i < kQueries; ++i) {
            for (uint32_t c = 0u; c < 3u; ++c) {
                walkR += walk[i].targetFrontRgb[c];
                walkT += walk[i].targetBackRgb[c];
                netR += learned[i].frontReflectance[c];
                netT += learned[i].backlitTransmittance[c];
            }
        }
        std::printf("  Learned light against long walks: reflected %+.1f%%, transmitted %+.1f%%\n",
                    100.0 * (netR / walkR - 1.0), 100.0 * (netT / walkT - 1.0));
        CHECK(std::abs(netR / walkR - 1.0) < 0.04 && std::abs(netT / walkT - 1.0) < 0.04,
              "the network learns the mean of noisy targets");
    }

    // Set up VkBssrdfSession with the freshly baked model
    cybssrdf::vk::VkBssrdfSessionCreateInfo sinfo{};
    sinfo.backend = cybssrdf::Backend::NeuralAuto;
    sinfo.shaderSource = shaderSrc;
    auto sess = cybssrdf::vk::VkBssrdfSession::create(ctx, bakeRes.value().model, sinfo).value();
    CHECK(sess.uploadWeightsSync(host.queue(), host.commandPool(), bakeRes.value().model).ok(), "upload baked model");

    // Render backlit validation scene at 320x180:
    //   - Ground Truth: Random-Walk, 512 SPP over 16 submissions (one alone lasts over 2 s on an integrated GPU)
    //   - Analytical Burley: 16 SPP
    //   - CyBSSRDF Mode 1 (1 probe via cynnlEvalInline BDA): 16 SPP
    cybssrdf::SceneRenderParams rp{};
    rp.width = 320u;
    rp.height = 180u;
    rp.seed = 1337u;

    const size_t nPix = static_cast<size_t>(rp.width) * rp.height;
    const VkDeviceSize imgBytes = nPix * 3u * sizeof(float);
    const VkDeviceSize maskBytes = nPix * sizeof(uint32_t);

    auto imgBuf = cynnl::vk::GpuBuffer::create(
        ctx, imgBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto maskBuf = cynnl::vk::GpuBuffer::create(
        ctx, maskBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
    auto prof = cynnl::vk::VkTimestampProfiler::create(ctx, 8u).value();

    auto runRender = [&](uint32_t method, uint32_t spp, std::vector<float>& outImg, double& outMs, uint32_t reps = 1u) {
        rp.spp = spp;
        Status recSt = Status::success();
        // Warmup dispatch
        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)sess.recordRenderScene(cmd, imgBuf.slice(), maskBuf.slice(), rp, method, {}, true);
        });
        auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
            prof.reset(cmd, 2u);
            prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            for (uint32_t r = 0u; r < reps; ++r) {
                recSt = sess.recordRenderScene(cmd, imgBuf.slice(), maskBuf.slice(), rp, method, {}, true);
                if (!recSt.ok()) return;
                ctx.barrierComputeToCompute(cmd);
            }
            prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
            ctx.barrierToHost(cmd);
        });
        CHECK(sub.ok() && recSt.ok(), "recordRenderScene succeeded");
        auto ticks = prof.readResults(2u).value();
        outMs = prof.ticksToMs(ticks[0], ticks[1]) / static_cast<double>(reps);
        outImg.resize(nPix * 3u);
        CHECK(imgBuf.downloadHost(outImg.data(), imgBytes).ok(), "download rendered image");
    };

    std::vector<float> imgGt, imgBurley, imgCy;
    double msGt512 = 0.0, msBurley16 = 0.0, msCy16 = 0.0;
    constexpr uint32_t kGtPasses = 16u;
    imgGt.assign(nPix * 3u, 0.0f);
    for (uint32_t pass = 0u; pass < kGtPasses; ++pass) {
        std::vector<float> img;
        double ms = 0.0;
        rp.seed = 1337u + pass;
        runRender(0u, 512u / kGtPasses, img, ms, 1u);
        msGt512 += ms;
        for (size_t i = 0u; i < img.size(); ++i) {
            imgGt[i] += img[i] / static_cast<float>(kGtPasses);
        }
    }
    rp.seed = 1337u;
    runRender(1u, 16u, imgBurley, msBurley16, 1u);
    runRender(2u, 16u, imgCy, msCy16, 1u);

    // Measure true 1080p (1920x1080, 4 SPP closeup backlit SSS) GPU speedup in DEVICE_LOCAL VRAM:
    // Random-Walk vs CyBSSRDF 1-probe (Inline CoopVec BDA when supported, else Batch + Mode 1).
    double msRw1080 = 1e9, msCy1080 = 1e9;
    {
        cybssrdf::SceneRenderParams bp{};
        bp.width = 1920u;
        bp.height = 1080u;
        bp.spp = 4u;
        bp.seed = 42u;
        bp.closeupEar = true;
        const uint32_t bPix = bp.width * bp.height;
        auto dImg = cynnl::vk::GpuBuffer::create(
            ctx, static_cast<VkDeviceSize>(bPix) * 3u * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
        auto dMask = cynnl::vk::GpuBuffer::create(
            ctx, static_cast<VkDeviceSize>(bPix) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();

        auto timeScene = [&](uint32_t method) -> double {
            double best = 1e9;
            for (int iter = 0; iter < 5; ++iter) {
                Status st = Status::success();
                auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
                    prof.reset(cmd, 2u);
                    prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                    st = sess.recordRenderScene(cmd, dImg.slice(), dMask.slice(), bp, method, {}, true);
                    prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                });
                CHECK(sub.ok() && st.ok(), "1080p timing dispatch ok");
                auto ticks = prof.readResults(2u).value();
                const double ms = prof.ticksToMs(ticks[0], ticks[1]);
                if (iter > 0 && ms < best) best = ms;
            }
            return best;
        };

        msRw1080 = timeScene(0u);
        if (sess.coopVecInlineActive()) {
            msCy1080 = timeScene(2u);
        } else {
            // Non-CoopVec GPUs (e.g. AMD Radeon): batch CyNNL (CoopMat/FP16) + 1-probe shading
            cybssrdf::vk::VkBssrdfSessionCreateInfo bInfo{};
            bInfo.backend = cybssrdf::Backend::NeuralAuto;
            bInfo.maxInferBatchSize = bPix;
            bInfo.shaderSource = shaderSrc;
            auto bSess = cybssrdf::vk::VkBssrdfSession::create(ctx, bakeRes.value().model, bInfo).value();
            CHECK(bSess.uploadWeightsSync(host.queue(), host.commandPool(), bakeRes.value().model).ok(), "upload batch sess");

            auto dFeats = cynnl::vk::GpuBuffer::create(
                ctx, static_cast<VkDeviceSize>(bPix) * cybssrdf::kFeatureDim * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
            auto dRaw = cynnl::vk::GpuBuffer::create(
                ctx, static_cast<VkDeviceSize>(bPix) * cybssrdf::kOutputDim * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT).value();
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                (void)bSess.recordRenderScene(cmd, dFeats.slice(), dMask.slice(), bp, 5u, {}, false);
            });
            for (int iter = 0; iter < 5; ++iter) {
                Status st = Status::success();
                auto sub = host.submitAndWait([&](VkCommandBuffer cmd) {
                    prof.reset(cmd, 2u);
                    prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                    st = bSess.recordInferBatch(cmd, dFeats.slice(), dRaw.slice(), bPix);
                    if (!st.ok()) return;
                    ctx.barrierComputeToCompute(cmd);
                    st = bSess.recordRenderScene(cmd, dImg.slice(), dMask.slice(), bp, 4u, dRaw.slice(), false);
                    prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                });
                CHECK(sub.ok() && st.ok(), "1080p batch timing ok");
                auto ticks = prof.readResults(2u).value();
                const double ms = prof.ticksToMs(ticks[0], ticks[1]);
                if (iter > 0 && ms < msCy1080) msCy1080 = ms;
            }
        }
    }

    std::vector<uint32_t> maskU32(nPix);
    CHECK(maskBuf.downloadHost(maskU32.data(), maskBytes).ok(), "download backlit mask");
    std::vector<uint8_t> maskU8(nPix);
    for (size_t i = 0u; i < nPix; ++i) {
        maskU8[i] = static_cast<uint8_t>(maskU32[i] != 0u ? 1u : 0u);
    }

    const auto mBurley = cybssrdf::computeImageMetrics(imgGt, imgBurley, rp.width, rp.height, maskU8);
    const auto mCy = cybssrdf::computeImageMetrics(imgGt, imgCy, rp.width, rp.height, maskU8);

    const double speedup = (msCy1080 > 1e-6) ? (msRw1080 / msCy1080) : 0.0;
    std::printf("  Backlit Scene (320x180, GT = Random-Walk 512 SPP in %.2f ms):\n", msGt512);
    std::printf("    Analytical Burley: PSNR=%.2f dB  RelMSE=%.4f | Backlit-zone PSNR=%.2f dB  RelMSE=%.4f\n",
                mBurley.psnrDb, mBurley.relMse, mBurley.backlitPsnrDb, mBurley.backlitRelMse);
    std::printf("    CyBSSRDF (1-probe): PSNR=%.2f dB  RelMSE=%.4f | Backlit-zone PSNR=%.2f dB  RelMSE=%.4f\n",
                mCy.psnrDb, mCy.relMse, mCy.backlitPsnrDb, mCy.backlitRelMse);
    std::printf("    1080p 4-SPP GPU time (DEVICE_LOCAL): Random-Walk=%.3f ms vs CyBSSRDF=%.3f ms (speedup = %.2fx)\n",
                msRw1080, msCy1080, speedup);

    CHECK(mCy.psnrDb > 27.0, "CyBSSRDF comes close to the ground truth (> 27 dB PSNR)");
    CHECK(mCy.backlitPsnrDb > mBurley.backlitPsnrDb + 2.0,
          "CyBSSRDF substantially outperforms Burley dipole on thin backlit geometry (+2 dB PSNR)");
    CHECK(mCy.relMse < mBurley.relMse * 0.5,
          "CyBSSRDF cuts overall scene RelMSE by >50% vs Burley dipole");
    CHECK(mCy.backlitRelMse < mBurley.backlitRelMse * 0.75,
          "CyBSSRDF substantially cuts thin backlit RelMSE vs Burley dipole");
    CHECK(speedup > 1.25, "CyBSSRDF 1-probe is faster than the Random-Walk on GPU");
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cynnl::vk::HeadlessHostOptions opts{};
    auto hostRes = cynnl::vk::HeadlessHost::create(opts);
    if (!hostRes.ok()) {
        std::fprintf(stderr, "HeadlessHost::create failed: %s\n", hostRes.status().message.c_str());
        return 1;
    }
    auto& host = *hostRes.value();
    const auto& caps = host.ctx().capabilities();
    std::printf("=== cybssrdf-tests-vulkan on %s (API %u.%u, CoopVec=%d CoopMat=%d DP4a=%d BDA=%d) ===\n",
                caps.deviceName.c_str(),
                VK_API_VERSION_MAJOR(caps.apiVersion), VK_API_VERSION_MINOR(caps.apiVersion),
                caps.supportsCoopVec ? 1 : 0, caps.canUseCoopMat16x16x16 ? 1 : 0,
                caps.supportsDp4a ? 1 : 0, caps.supportsBufferDeviceAddress ? 1 : 0);

    // Without an argument every group runs; otherwise those whose name contains one of the arguments.
    // "library" also loads the programs of a build without embedded SPIR-V, so it always runs there.
    uint32_t ran = 0u;
    auto selected = [&](std::string_view name) {
        bool on = (argc <= 1);
        for (int i = 1; i < argc; ++i) {
            on = on || name.find(argv[i]) != std::string_view::npos;
        }
        ran += on ? 1u : 0u;
        return on;
    };

    cybssrdf::vk::SpirvLibrary spirvLib;
    if (selected("library") || !cybssrdf::vk::hasEmbeddedSpirv()) {
        testSpirvLibraryAndExternalContext(host, spirvLib);
    }
    const cybssrdf::vk::IShaderBinarySource* src = cybssrdf::vk::hasEmbeddedSpirv() ? nullptr : &spirvLib;

    if (selected("inference")) testCpuGpuParity(host, src);
    if (selected("inference-decode")) testDecodeConstantsGpu(host, src);
    if (selected("walk-reference")) testReferenceWalkGpuCpu(host, src);
    if (selected("walk-energy")) testReferenceWalkEnergyGpu(host, src);
    if (selected("walk-scale")) testReferenceWalkScaleGpu(host, src);
    if (selected("walk-infinite")) testInfiniteLengthsGpu(host, src);
    if (selected("walk-queries")) testTrainingQueriesGpuCpu(host, src);
    if (selected("large-batches")) testLargeBatches(host, src);
    if (selected("scene-reference")) testSceneReferenceGpuCpu(host, src);
    if (selected("walk-parity")) testRandomWalkAndLossGpuParity(host, src);
    if (selected("bake-scene")) testGpuBakingAndBacklitScene(host, src);
    CHECK(ran > 0u, "at least one test group matches the arguments");

    if (gFailures == 0) {
        std::printf("\nALL cybssrdf-tests-vulkan PASSED on %s!\n", caps.deviceName.c_str());
        return 0;
    }
    std::fprintf(stderr, "\ncybssrdf-tests-vulkan FAILED with %d failure(s).\n", gFailures);
    return 1;
}
