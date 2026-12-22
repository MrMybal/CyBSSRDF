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
#include "cynnl/core/serializer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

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
        q.geom = {0.15f, 0.05f, 0.3f, 0.35f};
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

// A save that fails must leave the previous file as it was, and no temporary file behind
void testFailedSaveKeepsOldFile() {
    std::printf("[TEST] A failed save keeps the previous file...\n");
    using namespace cybssrdf;
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "cybssrdf_save_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
    const fs::path file = dir / fs::path(u8"modèle.cybssrdf");
    const auto oldModel = BssrdfModel::create(ModelPreset::Tiny, MaterialPreset::HumanSkin, 1ull).value();
    const auto newModel = BssrdfModel::create(ModelPreset::Balanced, MaterialPreset::Jade, 2ull).value();
    auto presetOnDisk = [&]() {
        const auto m = loadModelFromFile(file);
        return m.ok() ? m.value().preset() : ModelPreset::Custom;
    };
    auto fileCount = [&]() { return std::distance(fs::directory_iterator(dir), fs::directory_iterator{}); };

    CHECK(saveModelToFile(oldModel, file).ok() && presetOnDisk() == ModelPreset::Tiny, "first save");
    CHECK(saveModelToFile(newModel, file).ok() && presetOnDisk() == ModelPreset::Balanced, "a save replaces the file");
    CHECK(saveModelToFile(oldModel, file).ok() && presetOnDisk() == ModelPreset::Tiny, "and again");
    CHECK(fileCount() == 1, "a successful save leaves one file");

    // The destination cannot be replaced by a file: it must not be deleted either
    const fs::path folder = dir / "folder";
    fs::create_directories(folder);
    const bool folderSaved = saveModelToFile(newModel, folder).ok();
    std::printf("  over an empty folder: save %s, folder %s\n", folderSaved ? "done" : "refused",
                fs::is_directory(folder) ? "kept" : "DELETED");
    CHECK(!folderSaved && fs::is_directory(folder), "an empty folder at the destination is not deleted");
    CHECK(fileCount() == 2, "no temporary file after a refused save");

#if defined(_WIN32)
    // Another program holds a file open. Without FILE_SHARE_DELETE, Windows refuses to rename or replace it.
    auto hold = [](const fs::path& p) {
        return CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    };
    {
        fs::path temporary = file;
        temporary += ".tmp"; // the name every save used to go through
        const HANDLE other = hold(temporary);
        const bool saved = saveModelToFile(newModel, file).ok();
        std::printf("  temporary file held by another program: save %s, model %s\n", saved ? "done" : "refused",
                    fs::exists(file) ? "present" : "LOST");
        CHECK(presetOnDisk() == (saved ? ModelPreset::Balanced : ModelPreset::Tiny), "the model on disk is not lost");
        CloseHandle(other);
        fs::remove(temporary, ec);
        CHECK(saveModelToFile(oldModel, file).ok(), "save again");
    }
    {
        const HANDLE other = hold(file);
        const bool saved = saveModelToFile(newModel, file).ok();
        CloseHandle(other);
        std::printf("  destination held by another program: save %s, model %s\n", saved ? "done" : "refused",
                    fs::exists(file) ? "present" : "LOST");
        CHECK(!saved && presetOnDisk() == ModelPreset::Tiny, "a file in use keeps its content and the error is reported");
    }
    {
        const auto write = fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write;
        fs::permissions(file, write, fs::perm_options::remove);
        const bool saved = saveModelToFile(newModel, file).ok();
        std::printf("  read-only destination: save %s\n", saved ? "done" : "refused");
        CHECK(!saved && presetOnDisk() == ModelPreset::Tiny, "a read-only file is not replaced");
        fs::permissions(file, write, fs::perm_options::add);
    }
    CHECK(fileCount() == 2, "no temporary file after the failed saves");
#endif
    fs::remove_all(dir, ec);
}

// Lengths: presets in centimetres by default, results independent of the unit, unit recorded in model files
void testLengthUnits() {
    std::printf("[TEST] Length units...\n");
    using namespace cybssrdf;
    const OpticalParams cm = getMaterialPreset(MaterialPreset::HumanSkin);
    const OpticalParams m = getMaterialPreset(MaterialPreset::HumanSkin, kMeterUnits);
    const OpticalParams mm = getMaterialPreset(MaterialPreset::HumanSkin, kMillimeterUnits);
    CHECK(std::abs(cm.meanFreePath.x - 0.48f) < 1e-6f, "red light travels 0.48 cm in skin by default");
    CHECK(std::abs(m.meanFreePath.x - 0.0048f) < 1e-8f, "or 0.0048 m");
    CHECK(std::abs(mm.meanFreePath.x - 4.8f) < 1e-5f, "or 4.8 mm");
    CHECK(std::memcmp(&cm, &static_cast<const OpticalParams&>(OpticalParams{}), sizeof(cm)) == 0,
          "default OpticalParams are the default skin preset");

    // The same physical query in metres gives the same features and the same reference light
    uint64_t rng = 0x5EEDull;
    float maxFeatureGap = 0.0f;
    float maxLightGap = 0.0f;
    for (uint32_t i = 0u; i < 64u; ++i) {
        OpticalParams opt{};
        GeometryParams geom{};
        Vec3 view{};
        sampleTrainingQuery(MaterialPreset::Universal, rng, opt, geom, view);
        CHECK(opt.referenceMfp() > 0.01f && opt.referenceMfp() < 3.0f, "training lengths are in centimetres");
        OpticalParams optM = opt;
        optM.meanFreePath = opt.meanFreePath * 0.01f;
        GeometryParams geomM = geom;
        geomM.radius = geom.radius * 0.01f;
        geomM.thickness = geom.thickness * 0.01f;
        const auto a = packFeatures(LocalSurfaceQuery{opt, describeGeometry(geom), view});
        const auto b = packFeatures(LocalSurfaceQuery{optM, describeGeometry(geomM), view});
        for (uint32_t f = 0u; f < kFeatureDim; ++f) {
            maxFeatureGap = std::max(maxFeatureGap, std::abs(a[f] - b[f]));
        }
        const auto ta = estimateRandomWalkTarget(opt, geom, view, 512u, 40ull + i);
        const auto tb = estimateRandomWalkTarget(optM, geomM, view, 512u, 40ull + i);
        maxLightGap = std::max(maxLightGap, std::abs(ta.targetFrontRgb[0] - tb.targetFrontRgb[0])
                                          + std::abs(ta.targetBackRgb[0] - tb.targetBackRgb[0]));
    }
    std::printf("  centimetres vs metres: features differ by %.2e, reference light by %.4f\n", maxFeatureGap, maxLightGap);
    CHECK(maxFeatureGap < 1e-5f, "features do not depend on the unit");
    CHECK(maxLightGap < 0.1f, "reference light does not depend on the unit (512 walks)");

    // The file records the unit of its reference material; files written before did not and use metres
    const auto model = BssrdfModel::create(ModelPreset::Tiny, MaterialPreset::HumanSkin, 3ull).value();
    CHECK(model.metadata().unitsPerMeter == kDefaultUnitsPerMeter, "a new model records centimetres");
    auto bytes = serializeModel(model).value();
    CHECK(deserializeModel(bytes).value().metadata().unitsPerMeter == kCentimeterUnits, "the unit survives a round trip");
    auto withUnit = [&](float unit) {
        auto file = bytes;
        CybssrdfFileHeader hdr{};
        std::memcpy(&hdr, file.data(), sizeof(hdr));
        std::memcpy(file.data() + sizeof(hdr) + offsetof(CybssrdfMetadata, unitsPerMeter), &unit, sizeof(unit));
        hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(file).subspan(sizeof(hdr)));
        hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 44u));
        std::memcpy(file.data(), &hdr, sizeof(hdr));
        return deserializeModel(file);
    };
    const auto old = withUnit(0.0f);
    CHECK(old.ok() && old.value().metadata().unitsPerMeter == kMeterUnits, "a file without a unit is in metres");
    CHECK(!withUnit(-1.0f).ok(), "a negative unit is refused");
}

// Networks the inline shaders cannot evaluate (fixed 48-wide arrays, plain 16-float input) must be refused
void testUnsupportedNetworksRefused() {
    std::printf("[TEST] Networks the shaders cannot evaluate are refused...\n");
    using namespace cybssrdf;
    struct Case {
        const char* name;
        cynnl::NetworkConfig cfg;
        bool accepted;
    };
    std::vector<Case> cases;
    for (const uint32_t width : {16u, 32u, 48u, 64u, 80u, 128u}) {
        cynnl::NetworkConfig cfg = makePresetNetworkConfig(ModelPreset::Balanced);
        cfg.mlp.hiddenWidth = width;
        cases.push_back({"hidden width", cfg, width <= 48u});
    }
    {
        cynnl::NetworkConfig cfg = makePresetNetworkConfig(ModelPreset::Balanced);
        cfg.encoding = cynnl::EncodingConfig::makeFrequency(kFeatureDim, 1u, true);
        cases.push_back({"frequency encoding", cfg, false});
    }

    // A valid file whose network is swapped for each case below
    const auto good = BssrdfModel::create(ModelPreset::Balanced, MaterialPreset::HumanSkin, 5ull).value();
    const auto goodBytes = serializeModel(good).value();
    for (const Case& c : cases) {
        auto net = cynnl::CpuNetwork::create(c.cfg);
        CHECK(net.ok(), "CyNNL accepts the network");
        if (!net.ok()) continue;
        const auto blob = cynnl::serializeNetwork(net.value()).value();

        const auto made = BssrdfModel::fromNetwork(std::move(net.value()), ModelPreset::Custom,
                                                   MaterialPreset::HumanSkin, CybssrdfMetadata{});
        std::printf("  %s, width %u: fromNetwork %s\n", c.name, c.cfg.mlp.hiddenWidth, made.ok() ? "accepts" : "refuses");
        CHECK(made.ok() == c.accepted, "fromNetwork accepts only what the shaders evaluate");

        CybssrdfFileHeader hdr{};
        std::memcpy(&hdr, goodBytes.data(), sizeof(hdr));
        std::vector<uint8_t> file(goodBytes.begin(), goodBytes.begin() + sizeof(hdr) + sizeof(CybssrdfMetadata));
        file.insert(file.end(), blob.begin(), blob.end());
        hdr.cynnlBlobSize = static_cast<uint32_t>(blob.size());
        hdr.totalFileSize = file.size();
        hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(file).subspan(sizeof(hdr)));
        hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 44u));
        std::memcpy(file.data(), &hdr, sizeof(hdr));
        const auto loaded = deserializeModel(file);
        CHECK(loaded.ok() == c.accepted, "deserializeModel accepts only what the shaders evaluate");
    }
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
    const float dRef = 0.48f;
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

// Targets come from a few walks, so they are noisy. What the network should learn is their mean: there, the
// gradients of the different targets must cancel out.
void testLossMinimumIsTheMean() {
    std::printf("[TEST] The loss leads to the mean of noisy targets...\n");
    using namespace cybssrdf;
    constexpr uint32_t kTargets = 4u;
    const float front[kTargets] = {0.0f, 0.1f, 0.5f, 1.4f}; // mean 0.5
    const float back[kTargets] = {0.0f, 0.0f, 0.2f, 1.0f};  // mean 0.3
    const float distant[kTargets] = {0.0f, 0.0f, 0.1f, 0.7f};   // mean 0.2
    std::array<BssrdfTrainTarget, kTargets> targets{};
    std::array<float, kTargets * kOutputDim> raw{}, grads{};
    auto logit = [](float p) { return std::log(p / (1.0f - p)); };
    for (uint32_t i = 0u; i < kTargets; ++i) {
        for (uint32_t c = 0u; c < 3u; ++c) {
            targets[i].targetFrontRgb[c] = front[i];
            targets[i].targetBackRgb[c] = back[i];
            targets[i].targetFarRgb[c] = distant[i];
            raw[i * kOutputDim + 7u + c] = logit(0.5f);
            raw[i * kOutputDim + 10u + c] = logit(0.3f / (1.0f - 0.5f));
            raw[i * kOutputDim + 13u + c] = logit(0.2f / 0.5f);
        }
    }
    const auto loss = computeBatchLossAndGrad(raw, targets, grads, kTargets);
    float worst = 0.0f, largest = 0.0f;
    for (uint32_t d = 7u; d < kOutputDim; ++d) {
        float sum = 0.0f;
        for (uint32_t i = 0u; i < kTargets; ++i) {
            sum += grads[i * kOutputDim + d];
            largest = std::max(largest, std::abs(grads[i * kOutputDim + d]));
        }
        worst = std::max(worst, std::abs(sum));
    }
    std::printf("  at the mean: gradient %.2e (largest of one target %.2e), loss %.4f\n", worst, largest, loss.total);
    CHECK(worst < 1e-6f, "the loss is lowest at the mean of the targets");
    CHECK(loss.frontRelL2 > 0.0f && loss.backRelL2 > 0.0f && loss.farRelL2 > 0.0f, "noise gives a positive loss");

    // One exact target: nothing left to learn
    std::array<BssrdfTrainTarget, 1> exact{};
    for (uint32_t c = 0u; c < 3u; ++c) {
        exact[0].targetFrontRgb[c] = 0.5f;
        exact[0].targetBackRgb[c] = 0.3f;
        exact[0].targetFarRgb[c] = 0.2f;
    }
    const auto none = computeBatchLossAndGrad({raw.data(), kOutputDim}, exact, {grads.data(), kOutputDim}, 1u);
    CHECK(none.frontRelL2 < 1e-6f && none.backRelL2 < 1e-6f && none.farRelL2 < 1e-6f, "no loss on the exact value");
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

// 5. The reference walk against two independent references: Chandrasekhar's exact solution and an analog walk
struct WalkMean {
    cybssrdf::Vec3 front{};
    cybssrdf::Vec3 back{};
    cybssrdf::Vec3 frontErr{}; // standard error of the mean
    cybssrdf::Vec3 backErr{};
    double exitRate = 0.0;
};

// Averages `walks` results of trace(rng), spread over the thread pool with one seed per chunk. The seeds are
// hashed: the library's generator advances by a constant, so evenly spaced seeds would replay one sequence.
template <typename TraceFn>
WalkMean averageWalks(uint32_t walks, uint64_t seed, const TraceFn& trace) {
    constexpr uint32_t kChunks = 256u;
    struct Sums {
        double v[6] = {};
        double sq[6] = {};
        uint64_t exits = 0u;
    };
    std::vector<Sums> sums(kChunks);
    const uint32_t perChunk = walks / kChunks;
    cynnl::parallelFor(kChunks, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t k = begin; k < end; ++k) {
            uint64_t rng = seed * 1000003ull + k + 1u;
            rng = (rng ^ (rng >> 30u)) * 0xbf58476d1ce4e5b9ull;
            rng = (rng ^ (rng >> 27u)) * 0x94d049bb133111ebull;
            rng ^= rng >> 31u;
            for (uint32_t w = 0u; w < perChunk; ++w) {
                const cybssrdf::RandomWalkPathResult r = trace(rng);
                if (!r.exited) {
                    continue;
                }
                ++sums[k].exits;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const double x = r.throughput[c];
                    const uint32_t slot = c + (r.isBacklit ? 3u : 0u);
                    sums[k].v[slot] += x;
                    sums[k].sq[slot] += x * x;
                }
            }
        }
    }, 1u);

    Sums all{};
    for (const Sums& s : sums) {
        all.exits += s.exits;
        for (uint32_t i = 0u; i < 6u; ++i) {
            all.v[i] += s.v[i];
            all.sq[i] += s.sq[i];
        }
    }
    const double n = static_cast<double>(perChunk) * kChunks;
    WalkMean out{};
    out.exitRate = static_cast<double>(all.exits) / n;
    for (uint32_t i = 0u; i < 6u; ++i) {
        const double mean = all.v[i] / n;
        const double err = std::sqrt(std::max(all.sq[i] / n - mean * mean, 0.0) / n);
        (i < 3u ? out.front : out.back)[i % 3u] = static_cast<float>(mean);
        (i < 3u ? out.frontErr : out.backErr)[i % 3u] = static_cast<float>(err);
    }
    return out;
}

WalkMean averageLibraryWalks(const cybssrdf::OpticalParams& opt, const cybssrdf::GeometryParams& geom,
                             const cybssrdf::Vec3& view, uint32_t walks, uint64_t seed,
                             const cybssrdf::RandomWalkConfig& cfg = {}) {
    return averageWalks(walks, seed, [&](uint64_t& rng) {
        return cybssrdf::traceRandomWalkSingle(opt, geom, view, rng, cfg);
    });
}

// Analog walk: one channel at a time, absorption drawn at each collision, weight always 1. No spectral
// weighting, roulette or bounce limit, so nothing the library does to save time can bias it.
cybssrdf::RandomWalkPathResult traceAnalogWalk(const cybssrdf::OpticalParams& opt,
                                               const cybssrdf::GeometryParams& geom,
                                               const cybssrdf::Vec3& view, uint32_t channel, uint64_t& state) {
    using namespace cybssrdf;
    auto next = [&state]() -> float {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t x = state ^ (state >> 33u);
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33u;
        return static_cast<float>(x >> 40u) * (1.0f / 16777216.0f);
    };
    RandomWalkPathResult res{};
    const Vec3 up{0.0f, 0.0f, 1.0f};
    const float push = 1e-4f * opt.referenceMfp();
    const float mfp = opt.meanFreePath[channel];
    const float alpha = diffuseAlbedoToSingleScatter(opt.diffuseAlbedo[channel], opt.anisotropy);
    Vec3 dir{};
    if (next() < fresnelDielectric(view.z, opt.ior) || !refractDirection(view, up, opt.ior, dir)) {
        return res;
    }
    Vec3 pos{0.0f, 0.0f, -push};
    for (;;) {
        const BoundaryHit hit = intersectInteriorBoundary(geom, pos, dir);
        const float dist = -std::log(1.0f - next()) * mfp;
        if (hit.hit && dist >= hit.t) {
            const float cosN = dot(dir, hit.outwardNormal);
            if (next() < fresnelDielectric(std::max(cosN, 0.0f), 1.0f / opt.ior)) {
                dir = normalize(dir - hit.outwardNormal * (2.0f * cosN));
                pos = hit.position - hit.outwardNormal * push;
                continue;
            }
            res.exited = true;
            res.isBacklit = hit.outwardNormal.z < 0.0f;
            res.throughput[channel] = 1.0f;
            return res;
        }
        if (next() >= alpha) {
            return res; // absorbed
        }
        pos += dir * dist;
        const float u1 = next();
        const float u2 = next();
        dir = sampleHenyeyGreenstein(dir, opt.anisotropy, u1, u2);
    }
}

// Reflectance of an index-matched half-space with isotropic scattering, lit along its normal:
// 1 - sqrt(1 - a) H(1), with Chandrasekhar's H function solved by fixed-point iteration.
double halfSpaceReflectance(double a) {
    constexpr int kNodes = 2000;
    std::vector<double> h(kNodes, 1.0);
    auto evalH = [&](double mu) {
        double integral = 0.0;
        for (int i = 0; i < kNodes; ++i) {
            const double m = (i + 0.5) / kNodes;
            integral += m * h[static_cast<size_t>(i)] / (mu + m) / kNodes;
        }
        return 1.0 / (std::sqrt(1.0 - a) + 0.5 * a * integral);
    };
    for (int iter = 0; iter < 60; ++iter) {
        std::vector<double> nextH(kNodes);
        for (int i = 0; i < kNodes; ++i) {
            nextH[static_cast<size_t>(i)] = 0.5 * (h[static_cast<size_t>(i)] + evalH((i + 0.5) / kNodes));
        }
        h.swap(nextH);
    }
    return 1.0 - std::sqrt(1.0 - a) * evalH(1.0);
}

bool agreesWithin(float a, float errA, float b, float errB, float sigmas = 4.0f) {
    return std::abs(a - b) <= sigmas * std::sqrt(errA * errA + errB * errB) + 1e-4f;
}

void testReferenceWalkUnbiased() {
    std::printf("[TEST] Reference walk against exact and analog solutions...\n");
    using namespace cybssrdf;
    const Vec3 view{0.0f, 0.0f, 1.0f};
    constexpr uint32_t kWalks = 1u << 18u;

    // A. Exact half-space solution
    for (const float rho : {0.30f, 0.80f, 0.95f, 0.99f}) {
        OpticalParams opt{};
        opt.diffuseAlbedo = {rho, rho, rho};
        opt.meanFreePath = {0.005f, 0.005f, 0.005f};
        opt.anisotropy = 0.0f;
        opt.ior = 1.0f;
        const double alpha = diffuseAlbedoToSingleScatter(rho, 0.0f);
        const float exact = static_cast<float>(halfSpaceReflectance(alpha));
        const WalkMean m = averageLibraryWalks(opt, GeometryParams{}, view, kWalks, 11ull);
        std::printf("  half-space, single-scatter albedo %.4f: exact=%.4f walk=%.4f +/- %.4f\n",
                    alpha, exact, m.front.x, m.frontErr.x);
        CHECK(agreesWithin(m.front.x, m.frontErr.x, exact, 0.0f), "half-space reflectance matches the exact solution");
    }

    // B. Every shape with materials whose channels have different path lengths and albedos
    for (const MaterialPreset preset : {MaterialPreset::HumanSkin, MaterialPreset::CandleWax, MaterialPreset::WhiteMarble}) {
        const OpticalParams opt = getMaterialPreset(preset);
        const float dRef = opt.referenceMfp();
        for (uint32_t shape = 0u; shape < 5u; ++shape) {
            GeometryParams geom{};
            geom.shape = shape;
            geom.thickness = 2.0f * dRef;
            geom.radius = 3.0f * dRef;
            geom.wedgeSlope = 0.2f;
            const WalkMean m = averageLibraryWalks(opt, geom, view, kWalks, 100ull + shape);
            Vec3 front{}, back{};
            for (uint32_t c = 0u; c < 3u; ++c) {
                const WalkMean ref = averageWalks(kWalks, 7000ull + 10ull * shape + c, [&](uint64_t& rng) {
                    return traceAnalogWalk(opt, geom, view, c, rng);
                });
                front[c] = ref.front[c];
                back[c] = ref.back[c];
                CHECK(agreesWithin(m.front[c], m.frontErr[c], ref.front[c], ref.frontErr[c]),
                      "front reflectance matches the analog walk");
                CHECK(agreesWithin(m.back[c], m.backErr[c], ref.back[c], ref.backErr[c]),
                      "back transmittance matches the analog walk");
            }
            std::printf("  %-6s shape %u: R walk=(%.3f, %.3f, %.3f) analog=(%.3f, %.3f, %.3f) | "
                        "T walk=(%.3f, %.3f, %.3f) analog=(%.3f, %.3f, %.3f)\n",
                        materialPresetName(preset), shape,
                        m.front.x, m.front.y, m.front.z, front.x, front.y, front.z,
                        m.back.x, m.back.y, m.back.z, back.x, back.y, back.z);
        }
    }

    // C. Training targets average a few walks only: their mean must still be the long-run one
    {
        const OpticalParams opt = getMaterialPreset(MaterialPreset::HumanSkin);
        GeometryParams geom{};
        geom.shape = static_cast<uint32_t>(GeometryShape::ThinSlab);
        geom.thickness = 0.5f * opt.referenceMfp();
        const WalkMean m = averageLibraryWalks(opt, geom, view, kWalks, 500ull);
        constexpr uint32_t kTargets = 8192u;
        std::vector<BssrdfTrainTarget> targets(kTargets);
        cynnl::parallelFor(kTargets, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t i = begin; i < end; ++i) {
                targets[i] = estimateRandomWalkTarget(opt, geom, view, 32u, 60000ull + i);
            }
        }, 64u);
        double front = 0.0, back = 0.0;
        for (const BssrdfTrainTarget& t : targets) {
            front += t.targetFrontRgb[0] / static_cast<double>(kTargets);
            back += t.targetBackRgb[0] / static_cast<double>(kTargets);
        }
        std::printf("  32-walk targets, thin skin: R=%.4f T=%.4f (long run %.4f, %.4f)\n",
                    front, back, m.front.x, m.back.x);
        // Both sides trace the same number of walks, so their standard errors are equal
        CHECK(agreesWithin(static_cast<float>(front), m.frontErr.x, m.front.x, m.frontErr.x), "32-walk targets keep the mean reflectance");
        CHECK(agreesWithin(static_cast<float>(back), m.backErr.x, m.back.x, m.backErr.x), "32-walk targets keep the mean transmittance");
    }
}

// 6. Without absorption (albedo 1), all the light that enters must come out: Fresnel + R + T = 1
void testReferenceWalkEnergy() {
    std::printf("[TEST] Reference walk energy without absorption...\n");
    using namespace cybssrdf;
    const Vec3 view{0.0f, 0.0f, 1.0f};
    constexpr uint32_t kWalks = 1u << 16u;
    CHECK(diffuseAlbedoToSingleScatter(1.0f, 0.0f) == 1.0f && diffuseAlbedoToSingleScatter(1.0f, 0.8f) == 1.0f,
          "a diffuse albedo of 1 absorbs nothing");

    for (const float ior : {1.0f, 1.4f}) {
        for (const bool spectral : {false, true}) {
            OpticalParams opt{};
            opt.diffuseAlbedo = {1.0f, 1.0f, 1.0f};
            opt.anisotropy = 0.5f;
            opt.ior = ior;
            const float mfp = 0.005f;
            opt.meanFreePath = spectral ? Vec3{mfp, 0.35f * mfp, 0.15f * mfp} : Vec3{mfp, mfp, mfp};
            const float fSpec = fresnelDielectric(1.0f, ior);
            // The half-space and the wedge let a few walks go beyond the bounce limit: only closed shapes are exact
            for (const GeometryShape shape : {GeometryShape::ThinSlab, GeometryShape::Sphere, GeometryShape::Cylinder}) {
                GeometryParams geom{};
                geom.shape = static_cast<uint32_t>(shape);
                geom.thickness = 4.0f * mfp;
                geom.radius = 3.0f * mfp;
                const WalkMean m = averageLibraryWalks(opt, geom, view, kWalks, 900ull + geom.shape);
                for (uint32_t c = 0u; c < 3u; ++c) {
                    const float total = fSpec + m.front[c] + m.back[c];
                    const bool exact = !spectral && ior == 1.0f; // every walk then comes out with a weight of 1
                    const float tolerance = exact ? 1e-3f : 4.0f * (m.frontErr[c] + m.backErr[c]) + 1e-3f;
                    CHECK(std::abs(total - 1.0f) <= tolerance, "Fresnel + R + T = 1 without absorption");
                    if (exact) {
                        CHECK(m.exitRate > 0.999999, "no walk is lost without absorption");
                    }
                }
                std::printf("  ior %.1f %-8s shape %u: Fresnel + R + T = (%.4f, %.4f, %.4f), walks out %.4f\n",
                            ior, spectral ? "spectral" : "grey", geom.shape,
                            fSpec + m.front.x + m.back.x, fSpec + m.front.y + m.back.y, fSpec + m.front.z + m.back.z,
                            m.exitRate);
            }
        }
    }
}

// 7. Cyngine conventions test: custom IParallelExecutor & setHostAllocator
// Multiplying every length by a power of two only shifts float exponents: any difference in the results reveals
// a constant that carries a unit
void testScaleInvariance() {
    std::printf("[TEST] Results at any scale...\n");
    using namespace cybssrdf;
    constexpr uint32_t kQueries = 200u;
    for (const int exponent : {-30, -12, 12, 30}) {
        const float s = std::ldexp(1.0f, exponent);
        uint32_t walk = 0u, geometry = 0u, burley = 0u, lobes = 0u;
        uint64_t rng = 0xB4ull;
        for (uint32_t i = 0u; i < kQueries; ++i) {
            OpticalParams opt{};
            GeometryParams geom{};
            Vec3 view{};
            sampleTrainingQuery(MaterialPreset::Universal, rng, opt, geom, view);
            OpticalParams optS = opt;
            optS.meanFreePath = opt.meanFreePath * s;
            GeometryParams geomS = geom;
            geomS.radius = geom.radius * s;
            geomS.thickness = geom.thickness * s;

            const BssrdfTrainTarget a = estimateRandomWalkTarget(opt, geom, view, 64u, 900ull + i);
            const BssrdfTrainTarget b = estimateRandomWalkTarget(optS, geomS, view, 64u, 900ull + i);
            walk += (std::memcmp(&a, &b, sizeof(a)) != 0) ? 1u : 0u;

            const LocalGeometryDescriptor d = describeGeometry(geom);
            const LocalGeometryDescriptor dS = describeGeometry(geomS);
            const float st = (d.thickness == kInfiniteThickness) ? 1.0f : s;
            geometry += (dS.thickness != d.thickness * st || dS.thicknessAvg != d.thicknessAvg * st
                         || dS.kappa1 != d.kappa1 / s || dS.kappa2 != d.kappa2 / s) ? 1u : 0u;
            geometry += (packFeatures(LocalSurfaceQuery{opt, d, view})
                         != packFeatures(LocalSurfaceQuery{optS, dS, view})) ? 1u : 0u;

            const DecodedBssrdfParams p = evalBurleyFallback(LocalSurfaceQuery{opt, d, view});
            const DecodedBssrdfParams pS = evalBurleyFallback(LocalSurfaceQuery{optS, dS, view});
            burley += (std::memcmp(&p, &pS, sizeof(p)) != 0) ? 1u : 0u;
            const BurleyParams bp = makeBurleyParams(opt);
            const BurleyParams bpS = makeBurleyParams(optS);
            for (const float r : {0.0f, 1e-5f, 0.1f, 3.0f}) {
                const float x = r * opt.referenceMfp();
                burley += (evalBurleyProfile(x * s, bpS).y != evalBurleyProfile(x, bp).y / (s * s)) ? 1u : 0u;
            }
            burley += (sampleBurleyRadius(bpS.d.x, 0.3f) != sampleBurleyRadius(bp.d.x, 0.3f) * s) ? 1u : 0u;

            const float dRef = opt.referenceMfp();
            const PathTraceSample m = samplePathTraceSurrogate(p, dRef, 0.2f, 0.4f, 0.6f, 0.8f);
            const PathTraceSample mS = samplePathTraceSurrogate(p, dRef * s, 0.2f, 0.4f, 0.6f, 0.8f);
            const RealTimeEvalResult e = evalRealTimeMode(p, dRef);
            const RealTimeEvalResult eS = evalRealTimeMode(p, dRef * s);
            const Vec2 off = m.tangentOffsetWorld;
            lobes += (mS.tangentOffsetWorld.x != off.x * s || mS.pdfWorld != m.pdfWorld / (s * s)
                      || eS.lobe1RadiusWorld.x != e.lobe1RadiusWorld.x * s
                      || evalMixturePdfWorld(p, off * s, dRef * s) != evalMixturePdfWorld(p, off, dRef) / (s * s)
                      || evalChromaticTransmittance(p, off * s, dRef * s, false).x
                             != evalChromaticTransmittance(p, off, dRef, false).x) ? 1u : 0u;
        }
        std::printf("  lengths x 2^%-3d: %u queries, differences: walk %u, geometry %u, Burley %u, lobes %u\n",
                    exponent, kQueries, walk, geometry, burley, lobes);
        CHECK(walk == 0u, "the reference walk does not depend on the scale");
        CHECK(geometry == 0u, "geometry descriptors and features follow the scale");
        CHECK(burley == 0u, "the Burley profile follows the scale");
        CHECK(lobes == 0u, "lobe evaluation and sampling follow the scale");
    }
}

// An engine may describe an opaque object by an infinite thickness, and a flat one by an infinite radius
void testInfiniteLengths() {
    std::printf("[TEST] Infinite thickness and radius...\n");
    using namespace cybssrdf;
    const float inf = std::numeric_limits<float>::infinity();
    const Vec3 view{0.0f, 0.0f, 1.0f};
    const OpticalParams skin = getMaterialPreset(MaterialPreset::HumanSkin);
    const auto halfSpace = packFeatures(LocalSurfaceQuery{skin, describeGeometry({}), view});
    CHECK(halfSpace[11] == 1.0f && halfSpace[12] == 1.0f, "a half-space has the largest thickness features");

    const auto model = BssrdfModel::create(ModelPreset::Tiny, MaterialPreset::HumanSkin, 5ull).value();
    auto neural = CpuBssrdfSession::create(&model).value();
    CpuBssrdfSessionCreateInfo info{};
    info.backend = Backend::AnalyticalBurley;
    auto burley = CpuBssrdfSession::create(nullptr, info).value();
    for (const float thickness : {inf, std::numeric_limits<float>::max(), 1e6f}) {
        const LocalSurfaceQuery q{skin, {0.0f, 0.0f, thickness, thickness}, view};
        const auto f = packFeatures(q);
        std::printf("  thickness %.3g: features 11 and 12 = %.7f, %.7f\n", thickness, f[11], f[12]);
        CHECK(std::abs(f[11] - 1.0f) < 1e-6f && std::abs(f[12] - 1.0f) < 1e-6f, "an infinite thickness gives 1");
        for (CpuBssrdfSession* session : {&neural, &burley}) {
            const auto r = session->evalRealTime(q).value();
            const float sum = r.frontReflectance.x + r.backlitTransmittance.x + r.lobe0RadiusWorld.x + r.lobe1ShiftWorld;
            CHECK(std::isfinite(sum), "an infinite thickness gives finite results");
        }
    }

    // The matching shapes behave like the half-space in the reference walk
    const auto flat = estimateRandomWalkTarget(skin, {}, view, 1u << 16u, 3ull);
    for (const GeometryShape shape : {GeometryShape::ThinSlab, GeometryShape::ThinWedge, GeometryShape::Sphere,
                                      GeometryShape::Cylinder}) {
        GeometryParams geom{};
        geom.shape = static_cast<uint32_t>(shape);
        geom.thickness = inf;
        geom.radius = inf;
        const auto f = packFeatures(LocalSurfaceQuery{skin, describeGeometry(geom), view});
        const auto t = estimateRandomWalkTarget(skin, geom, view, 1u << 16u, 3ull);
        std::printf("  shape %u: thickness features %.7f, %.7f | R = %.4f (half-space %.4f), T = %.4f\n",
                    geom.shape, f[11], f[12], t.targetFrontRgb[0], flat.targetFrontRgb[0], t.targetBackRgb[0]);
        for (uint32_t i = 0u; i < kFeatureDim; ++i) {
            CHECK(std::abs(f[i] - halfSpace[i]) < 1e-6f, "infinite shapes have the features of a half-space");
        }
        CHECK(std::abs(t.targetFrontRgb[0] - flat.targetFrontRgb[0]) < 0.015f && t.targetBackRgb[0] == 0.0f,
              "infinite shapes reflect like a half-space");
    }
}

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

// 8. CPU baking convergence test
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
        gThin.thickness = 0.15f; // 1.5 mm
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
        {"networks", testUnsupportedNetworksRefused},
        {"failed-save", testFailedSaveKeepsOldFile},
        {"units", testLengthUnits},
        {"lobes", testLobePdfIntegral},
        {"loss", testLossGradientFiniteDiff},
        {"loss-mean", testLossMinimumIsTheMean},
        {"furnace", testWhiteFurnaceEnergyConservation},
        {"walk", testReferenceWalkUnbiased},
        {"energy", testReferenceWalkEnergy},
        {"scale", testScaleInvariance},
        {"infinite", testInfiniteLengths},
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
