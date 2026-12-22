// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT

#include "cybssrdf/bake/baker.hpp"
#include "cybssrdf/core/burley.hpp"
#include "cybssrdf/core/features.hpp"
#include "cybssrdf/core/geometry.hpp"
#include "cybssrdf/core/lobes.hpp"
#include "cybssrdf/core/loss.hpp"
#include "cybssrdf/core/model.hpp"
#include "cybssrdf/core/optical.hpp"
#include "cybssrdf/core/random_walk.hpp"
#include "cybssrdf/core/scene.hpp"
#include "cybssrdf/core/serializer.hpp"
#include "cybssrdf/core/session_cpu.hpp"

#include "cynnl/core/executor.hpp"
#include "cynnl/core/host_allocator.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <vector>

namespace {

int gFailures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++gFailures;                                                                   \
        }                                                                                  \
    } while (false)

// 1. Test .cybssrdf serialization, round-trip inference parity, CRC32 & corruption rejection
void testSerializerCrc32() {
    std::printf("[TEST] .cybssrdf serialization & CRC32...\n");
    auto mRes = cybssrdf::BssrdfModel::create(cybssrdf::ModelPreset::Tiny, cybssrdf::MaterialPreset::HumanSkin, 123ull);
    CHECK(mRes.ok(), "BssrdfModel::create(Tiny) succeeded");
    auto& model = mRes.value();
    model.metadata().trainSteps = 77u;
    model.metadata().finalLoss = 0.1234f;

    auto bytesRes = cybssrdf::serializeModel(model);
    CHECK(bytesRes.ok(), "serializeModel succeeded");
    auto bytes = std::move(bytesRes.value());
    CHECK(bytes.size() > sizeof(cybssrdf::CybssrdfFileHeader) + sizeof(cybssrdf::CybssrdfMetadata),
          "serialized size > header + metadata");

    // Round-trip deserialize & bit-identical inference check
    auto loadedRes = cybssrdf::deserializeModel(bytes);
    CHECK(loadedRes.ok(), "deserializeModel succeeded");
    if (loadedRes.ok()) {
        const auto& loaded = loadedRes.value();
        CHECK(loaded.preset() == cybssrdf::ModelPreset::Tiny, "preset preserved");
        CHECK(loaded.material() == cybssrdf::MaterialPreset::HumanSkin, "material preserved");
        CHECK(loaded.metadata().trainSteps == 77u, "trainSteps preserved");
        CHECK(std::abs(loaded.metadata().finalLoss - 0.1234f) < 1e-6f, "finalLoss preserved");

        cybssrdf::LocalSurfaceQuery q{};
        q.optical = cybssrdf::getMaterialPreset(cybssrdf::MaterialPreset::HumanSkin);
        q.geom = {15.0f, 5.0f, 0.003f, 0.0035f};
        q.viewLocal = {0.2f, -0.1f, 0.9746794f};
        const auto f = cybssrdf::packFeatures(q);

        std::array<float, cybssrdf::kOutputDim> outA{}, outB{};
        model.network().infer(f, outA, 1u);
        loaded.network().infer(f, outB, 1u);
        float maxDiff = 0.0f;
        for (uint32_t i = 0u; i < cybssrdf::kOutputDim; ++i) {
            maxDiff = std::max(maxDiff, std::abs(outA[i] - outB[i]));
        }
        CHECK(maxDiff == 0.0f, "round-trip inference bit-identical");
    }

    // Corrupt header byte -> must fail CRC32
    {
        auto bad = bytes;
        bad[16] ^= 0xFFu;
        auto r = cybssrdf::deserializeModel(bad);
        CHECK(!r.ok() && r.status().code == cybssrdf::StatusCode::ChecksumMismatch,
              "corrupt header rejected with ChecksumMismatch");
    }

    // Corrupt payload byte -> must fail payload CRC32
    {
        auto bad = bytes;
        bad[bytes.size() - 5u] ^= 0x01u;
        auto r = cybssrdf::deserializeModel(bad);
        CHECK(!r.ok() && r.status().code == cybssrdf::StatusCode::ChecksumMismatch,
              "corrupt payload rejected with ChecksumMismatch");
    }

    // Truncated file -> must fail InvalidFormat
    {
        std::span<const uint8_t> trunc(bytes.data(), bytes.size() - 10u);
        auto r = cybssrdf::deserializeModel(trunc);
        CHECK(!r.ok() && r.status().code == cybssrdf::StatusCode::InvalidFormat,
              "truncated file rejected");
    }

    // File save + load round-trip
    const auto tmpFile = std::filesystem::temp_directory_path() / "cybssrdf_test_roundtrip.cybssrdf";
    CHECK(cybssrdf::saveModelToFile(model, tmpFile).ok(), "saveModelToFile succeeded");
    auto fileLoaded = cybssrdf::loadModelFromFile(tmpFile);
    CHECK(fileLoaded.ok(), "loadModelFromFile succeeded");
    std::error_code ec;
    std::filesystem::remove(tmpFile, ec);
}

// 2. Test spatial mixture PDF integral == 1.0 +/- 1e-3 (2D quadrature + world Jacobian + Burley integral)
void testLobePdfIntegral() {
    std::printf("[TEST] Spatial lobe PDF integral == 1.0 +/- 1e-3 & Burley integral...\n");
    const std::array<float, cybssrdf::kOutputDim> raw = {
        0.35f,  // pi logit
       -0.40f, -0.10f,  0.45f, // lobe 0: sx, sy, delta
        0.75f,  0.50f, -0.30f, // lobe 1: sx, sy, delta
        0.80f,  0.20f, -0.30f, // R
       -0.50f, -1.20f, -1.80f, // T_back
        1.10f,  0.10f, -1.40f  // w_far
    };
    const auto dec = cybssrdf::decodeBssrdfOutputs(raw);

    // 2D midpoint quadrature over [-12, 12]^2 with 400 x 400 grid
    constexpr int N = 400;
    constexpr float lo = -12.0f;
    constexpr float hi = 12.0f;
    constexpr float step = (hi - lo) / static_cast<float>(N);
    double integralDimless = 0.0;
    double integralFront[3] = {0.0, 0.0, 0.0};
    for (int iy = 0; iy < N; ++iy) {
        const float uy = lo + (static_cast<float>(iy) + 0.5f) * step;
        for (int ix = 0; ix < N; ++ix) {
            const float ux = lo + (static_cast<float>(ix) + 0.5f) * step;
            const cybssrdf::Vec2 u{ux, uy};
            integralDimless += static_cast<double>(cybssrdf::evalMixturePdfDimless(dec, u)) * step * step;
            const auto prof = cybssrdf::evalFrontProfileDimless(dec, u);
            for (int c = 0; c < 3; ++c) {
                integralFront[c] += static_cast<double>(prof[static_cast<uint32_t>(c)]) * step * step;
            }
        }
    }
    std::printf("  2D mixture PDF integral = %.6f (expected 1.0)\n", integralDimless);
    CHECK(std::abs(integralDimless - 1.0) < 1e-3, "2D mixture PDF integrates to 1.0 +/- 1e-3");

    for (uint32_t c = 0u; c < 3u; ++c) {
        CHECK(std::abs(integralFront[c] - static_cast<double>(dec.frontReflectance[c])) < 1e-3,
              "front chromatic profile integrates to frontReflectance");
    }

    // World-space PDF scaling invariance check
    const float dRef = 0.0048f;
    double integralWorld = 0.0;
    const float stepW = step * dRef;
    for (int iy = 0; iy < N; ++iy) {
        const float y = (lo + (static_cast<float>(iy) + 0.5f) * step) * dRef;
        for (int ix = 0; ix < N; ++ix) {
            const float x = (lo + (static_cast<float>(ix) + 0.5f) * step) * dRef;
            integralWorld += static_cast<double>(cybssrdf::evalMixturePdfWorld(dec, {x, y}, dRef)) * stepW * stepW;
        }
    }
    CHECK(std::abs(integralWorld - 1.0) < 1e-3, "world-space mixture PDF integrates to 1.0 +/- 1e-3");

    // Burley normalized diffusion integral == rho
    const auto skin = cybssrdf::getMaterialPreset(cybssrdf::MaterialPreset::HumanSkin);
    const auto bp = cybssrdf::makeBurleyParams(skin);
    double burleyIntR = 0.0;
    constexpr int M = 20000;
    const float rMax = 40.0f * bp.d.x;
    const float dr = rMax / static_cast<float>(M);
    for (int i = 0; i < M; ++i) {
        const float r = (static_cast<float>(i) + 0.5f) * dr;
        burleyIntR += 2.0 * cybssrdf::kPi * r * cybssrdf::evalBurleyProfileChannel(r, bp.albedo.x, bp.d.x) * dr;
    }
    std::printf("  Burley radial integral (R) = %.6f (expected rho=%.6f)\n", burleyIntR, bp.albedo.x);
    CHECK(std::abs(burleyIntR - bp.albedo.x) < 1e-3, "Burley profile integrates to diffuse albedo");
}

// 3. Analytical vs central finite-difference gradient check (NLL + front/back/far RelativeL2 + energy + ordering)
void testLossGradientFiniteDiff() {
    std::printf("[TEST] Finite-difference gradient check (NLL + RelativeL2 + energy conservation)...\n");

    // Test Case A: typical sample (NLL + front/back/far + ordering active)
    {
        const std::array<float, cybssrdf::kOutputDim> raw = {
            0.25f,
            0.60f, 0.30f, -0.35f,  // intentionally larger than lobe 1 so wOrder is active too!
            0.10f, -0.20f, 0.40f,
            0.70f, 0.15f, -0.45f,
            0.30f, -0.60f, -1.10f,
            0.90f, -0.20f, -0.80f
        };
        cybssrdf::BssrdfTrainTarget tgt{};
        tgt.targetFrontRgb[0] = 0.62f; tgt.targetFrontRgb[1] = 0.41f; tgt.targetFrontRgb[2] = 0.28f;
        tgt.targetBackRgb[0]  = 0.24f; tgt.targetBackRgb[1]  = 0.10f; tgt.targetBackRgb[2]  = 0.03f;
        tgt.targetFarRgb[0]   = 0.40f; tgt.targetFarRgb[1]   = 0.15f; tgt.targetFarRgb[2]   = 0.04f;
        tgt.entryU = 0.85f;
        tgt.entryV = -0.42f;
        tgt.entryWeight = 0.78f;

        const auto gc = cybssrdf::checkLossGradFiniteDiff(raw, tgt, 1e-3f, 5e-3f);
        std::printf("  Case A (full loss): maxAbsErr=%.3e maxRelErr=%.3e worstIdx=%u\n",
                    gc.maxAbsError, gc.maxRelError, gc.worstIndex);
        CHECK(gc.passed, "Case A finite-diff gradient check passed (< 5e-3 rel error)");
    }

    // Test Case B: high logits triggering the energy conservation penalty (R + T > energyCap)
    {
        const std::array<float, cybssrdf::kOutputDim> raw = {
           -0.65f,
           -0.30f, -0.10f, 0.15f,
            0.80f,  0.50f, -0.25f,
            3.50f,  2.80f, 2.20f,  // R near 0.97
            3.50f,  3.20f, 2.90f,  // T pushes R + T > 0.995 -> energy penalty active!
            0.40f, -0.10f, -0.70f
        };
        cybssrdf::BssrdfTrainTarget tgt{};
        tgt.targetFrontRgb[0] = 0.85f; tgt.targetFrontRgb[1] = 0.80f; tgt.targetFrontRgb[2] = 0.70f;
        tgt.targetBackRgb[0]  = 0.08f; tgt.targetBackRgb[1]  = 0.05f; tgt.targetBackRgb[2]  = 0.02f;
        tgt.targetFarRgb[0]   = 0.50f; tgt.targetFarRgb[1]   = 0.35f; tgt.targetFarRgb[2]   = 0.20f;
        tgt.entryU = -0.35f;
        tgt.entryV = 0.92f;
        tgt.entryWeight = 0.95f;

        // Verify energy penalty is strictly positive here
        std::array<float, cybssrdf::kOutputDim> g{};
        const auto bd = cybssrdf::computeSampleLossAndGrad(raw, tgt, g);
        CHECK(bd.energyPenalty > 0.0f, "energy conservation penalty is active for Case B");

        const auto gc = cybssrdf::checkLossGradFiniteDiff(raw, tgt, 2e-3f, 5e-3f);
        std::printf("  Case B (energy penalty active): maxAbsErr=%.3e maxRelErr=%.3e worstIdx=%u\n",
                    gc.maxAbsError, gc.maxRelError, gc.worstIndex);
        CHECK(gc.passed, "Case B finite-diff gradient check passed (< 5e-3 rel error)");
    }
}

// 4. White furnace test (energy conservation <= 1.0 + eps for Random-Walk, Burley, CyBSSRDF Mode 1 & 2)
void testWhiteFurnaceEnergyConservation() {
    std::printf("[TEST] White furnace energy conservation (<= 1.0 + eps)...\n");

    // A. Exact Random-Walk on thin slab, semi-infinite slab, sphere, wedge, cylinder with high albedo
    cybssrdf::OpticalParams whiteMat{};
    whiteMat.diffuseAlbedo = {0.98f, 0.98f, 0.98f};
    whiteMat.meanFreePath = {0.005f, 0.005f, 0.005f};
    whiteMat.anisotropy = 0.6f;
    whiteMat.ior = 1.4f;

    for (uint32_t shape = 0u; shape < 5u; ++shape) {
        cybssrdf::GeometryParams g{};
        g.shape = shape;
        g.radius = 0.015f;
        g.thickness = 0.004f;
        g.wedgeSlope = 0.25f;

        const cybssrdf::Vec3 view{0.0f, 0.0f, 1.0f};
        const float fSpec = cybssrdf::fresnelDielectric(view.z, whiteMat.ior);
        const auto tgt = cybssrdf::estimateRandomWalkTarget(whiteMat, g, view, 1024u, 777ull + shape);
        for (uint32_t c = 0u; c < 3u; ++c) {
            const float totalEnergy = fSpec + tgt.targetFrontRgb[c] + tgt.targetBackRgb[c];
            CHECK(totalEnergy <= 1.02f, "Random-Walk white furnace energy <= 1.02");
        }
    }

    // B. CyBSSRDF Mode 1 & Mode 2 + Analytical Burley across random extreme inputs
    auto mRes = cybssrdf::BssrdfModel::create(cybssrdf::ModelPreset::Balanced, cybssrdf::MaterialPreset::Universal, 99ull);
    CHECK(mRes.ok(), "model creation for white furnace succeeded");
    auto sessNeural = cybssrdf::CpuBssrdfSession::create(&mRes.value(), {cybssrdf::Backend::NeuralCpu, 128u}).value();
    auto sessBurley = cybssrdf::CpuBssrdfSession::create(nullptr, {cybssrdf::Backend::AnalyticalBurley, 128u}).value();

    std::vector<cybssrdf::LocalSurfaceQuery> queries(64u);
    uint64_t rng = 0xCAFEBABE1234ull;
    for (uint32_t i = 0u; i < 64u; ++i) {
        cybssrdf::OpticalParams opt{};
        cybssrdf::GeometryParams geom{};
        cybssrdf::Vec3 view{};
        cybssrdf::sampleTrainingQuery(cybssrdf::MaterialPreset::Universal, rng, opt, geom, view);
        queries[i] = {opt, cybssrdf::describeGeometry(geom), view};
    }

    std::vector<cybssrdf::DecodedBssrdfParams> decNeural(64u), decBurley(64u);
    CHECK(sessNeural.evalDecodedBatch(queries, decNeural).ok(), "neural batch eval ok");
    CHECK(sessBurley.evalDecodedBatch(queries, decBurley).ok(), "burley batch eval ok");

    float maxEnergyNeural = 0.0f;
    float maxEnergyBurley = 0.0f;
    for (uint32_t i = 0u; i < 64u; ++i) {
        for (uint32_t c = 0u; c < 3u; ++c) {
            const float eN = decNeural[i].frontReflectance[c] + decNeural[i].backlitTransmittance[c];
            const float eB = decBurley[i].frontReflectance[c] + decBurley[i].backlitTransmittance[c];
            maxEnergyNeural = std::max(maxEnergyNeural, eN);
            maxEnergyBurley = std::max(maxEnergyBurley, eB);
        }
    }
    std::printf("  White furnace max(R + T_back): neural=%.5f  burley=%.5f (limit <= 1.000)\n",
                maxEnergyNeural, maxEnergyBurley);
    CHECK(maxEnergyNeural <= 1.0f + 1e-4f, "CyBSSRDF structural energy conservation <= 1 + eps");
    CHECK(maxEnergyBurley <= 1.0f + 1e-4f, "Burley fallback energy conservation <= 1 + eps");

    // Mode 1 Monte Carlo white furnace check (expected value of frontTransmittance + backlitTransmittance <= 1)
    const auto& dec0 = decNeural[0];
    const float dRef0 = queries[0].optical.referenceMfp();
    cybssrdf::Vec3 mcSum{};
    constexpr uint32_t kMcSamples = 4096u;
    cynnl::Rng prng(4242ull);
    for (uint32_t s = 0u; s < kMcSamples; ++s) {
        const auto pts = cybssrdf::samplePathTraceSurrogate(
            dec0, dRef0, prng.nextUniform01(), prng.nextUniform01(), prng.nextUniform01(), prng.nextUniform01());
        mcSum += pts.frontTransmittance + pts.backlitTransmittance;
    }
    mcSum = mcSum / static_cast<float>(kMcSamples);
    std::printf("  Mode 1 MC white furnace estimate: (%.4f, %.4f, %.4f)\n", mcSum.x, mcSum.y, mcSum.z);
    for (uint32_t c = 0u; c < 3u; ++c) {
        const float expected = dec0.frontReflectance[c] + dec0.backlitTransmittance[c];
        CHECK(mcSum[c] <= 1.02f, "Mode 1 MC white furnace <= 1.02");
        CHECK(std::abs(mcSum[c] - expected) < 0.03f, "Mode 1 MC estimator unbiased vs analytic R + T_back");
    }
}

// 5. Cyngine conventions test: custom IParallelExecutor & setHostAllocator
struct CountingExecutor final : public cynnl::IParallelExecutor {
    std::atomic<uint32_t> calls{0u};
    void run(uint32_t taskCount, TaskFn task, void* context) override {
        calls.fetch_add(1u, std::memory_order_relaxed);
        for (uint32_t t = 0u; t < taskCount; ++t) {
            task(context, t);
        }
    }
    uint32_t concurrency() const noexcept override { return 4u; }
};

void testCyngineHooks() {
    std::printf("[TEST] Cyngine IParallelExecutor & HostAllocator integration...\n");
    CountingExecutor exec;
    cynnl::setParallelExecutor(&exec);

    const auto statsBefore = cynnl::hostMemoryStats();
    {
        cybssrdf::Vector<float> feats(128u * cybssrdf::kFeatureDim);
        cybssrdf::Vector<cybssrdf::BssrdfTrainTarget> tgts(128u);
        cybssrdf::generateRandomWalkBatchCpu(cybssrdf::MaterialPreset::HumanSkin, 128u, 4u, 77ull, feats, tgts);
        CHECK(cynnl::hostMemoryStats().allocatedBytes > statsBefore.allocatedBytes,
              "cynnl::Vector<T> tracked by cynnl::hostMemoryStats()");
    }
    CHECK(exec.calls.load() > 0u, "IParallelExecutor invoked by Random-Walk CPU batch generator");
    cynnl::setParallelExecutor(nullptr);
    cynnl::shutdownThreadPool();
}

// 6. CPU baking convergence test
void testCpuBakingConvergence() {
    std::printf("[TEST] CPU baking convergence (CyNNL trainStepFromOutputGrad)...\n");
    cybssrdf::BakeConfig cfg{};
    cfg.backend = cybssrdf::BakeBackend::Cpu;
    cfg.preset = cybssrdf::ModelPreset::Tiny;
    cfg.material = cybssrdf::MaterialPreset::HumanSkin;
    cfg.steps = 160u;
    cfg.batchSize = 256u;
    cfg.walksPerSample = 16u;
    cfg.learningRate = 8e-3f;
    cfg.seed = 2026ull;

    auto res = cybssrdf::bakeCpu(cfg);
    CHECK(res.ok(), "bakeCpu succeeded");
    if (res.ok()) {
        const auto& st = res.value().stats;
        std::printf("  CPU bake: initialLoss=%.4f -> finalLoss=%.4f (front=%.4f back=%.4f nll=%.4f, %.2fs)\n",
                    st.initialLoss, st.finalLoss, st.finalBreakdown.frontRelL2,
                    st.finalBreakdown.backRelL2, st.finalBreakdown.nll, st.elapsedSeconds);
        CHECK(std::isfinite(st.finalLoss), "finalLoss is finite");
        CHECK(st.finalLoss < st.initialLoss * 0.35f, "CPU baking converged significantly (>65% loss drop)");

        // Verify trained model predicts strong backlit transmittance on thin ear wedge vs semi-infinite slab
        auto sess = cybssrdf::CpuBssrdfSession::create(&res.value().model).value();
        const auto skin = cybssrdf::getMaterialPreset(cybssrdf::MaterialPreset::HumanSkin);

        cybssrdf::GeometryParams gThin{};
        gThin.shape = static_cast<uint32_t>(cybssrdf::GeometryShape::ThinWedge);
        gThin.thickness = 0.0015f;
        gThin.wedgeSlope = 0.15f;
        cybssrdf::LocalSurfaceQuery qThin{skin, cybssrdf::describeGeometry(gThin), {0.0f, 0.0f, 1.0f}};

        cybssrdf::GeometryParams gThick{};
        gThick.shape = static_cast<uint32_t>(cybssrdf::GeometryShape::SemiInfiniteSlab);
        cybssrdf::LocalSurfaceQuery qThick{skin, cybssrdf::describeGeometry(gThick), {0.0f, 0.0f, 1.0f}};

        const auto gtThin = cybssrdf::estimateRandomWalkTarget(skin, gThin, {0.0f, 0.0f, 1.0f}, 512u, 9001ull);
        const auto rtThin = sess.evalRealTime(qThin).value();
        const auto rtThick = sess.evalRealTime(qThick).value();
        std::printf("  Thin ear backlit R: pred=%.4f (RW GT=%.4f) vs thick slab pred=%.4f\n",
                    rtThin.backlitTransmittance.x, gtThin.targetBackRgb[0], rtThick.backlitTransmittance.x);
        CHECK(rtThin.backlitTransmittance.x > rtThick.backlitTransmittance.x + 0.15f,
              "Trained model distinguishes thin backlit geometry from semi-infinite slab");
    }
}

} // namespace

int main(int argc, char** argv) {
    // Without an argument every group runs; otherwise those whose name contains one of the arguments.
    struct TestGroup {
        const char* name;
        void (*run)();
    };
    const TestGroup groups[] = {
        {"serializer", testSerializerCrc32},
        {"lobes", testLobePdfIntegral},
        {"loss", testLossGradientFiniteDiff},
        {"furnace", testWhiteFurnaceEnergyConservation},
        {"hooks", testCyngineHooks},
        {"bake", testCpuBakingConvergence},
    };
    uint32_t ran = 0u;
    for (const TestGroup& g : groups) {
        bool selected = (argc <= 1);
        for (int i = 1; i < argc; ++i) {
            selected = selected || std::string_view(g.name).find(argv[i]) != std::string_view::npos;
        }
        if (selected) {
            g.run();
            ++ran;
        }
    }
    CHECK(ran > 0u, "at least one test group matches the arguments");

    if (gFailures == 0) {
        std::printf("\nALL cybssrdf-tests-cpu PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\ncybssrdf-tests-cpu FAILED with %d failure(s).\n", gFailures);
    return 1;
}
