// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/controllers/pairing.h"
#include "colmap/estimators/two_view_geometry.h"
#include "colmap/scene/reconstruction.h"

#include <filesystem>
#include <functional>

namespace colmap {

bool VerifySiftGPUParams(bool use_gpu);

bool VerifyCameraParams(const std::string& camera_model,
                        const std::string& params);

void RunGuidedGeometricVerifierImpl(
    const Reconstruction& reconstruction,
    const std::filesystem::path& database_path,
    const ExistingMatchedPairingOptions& pairing_options,
    const TwoViewGeometryOptions& geometry_options,
    int num_threads,
    std::function<bool()> check_if_stopped = {});

int RunFeatureExtractor(int argc, char** argv);
int RunFeatureImporter(int argc, char** argv);
int RunExhaustiveMatcher(int argc, char** argv);
int RunPreemptiveMatcher(int argc, char** argv);
int RunMatchesImporter(int argc, char** argv);
int RunSequentialMatcher(int argc, char** argv);
int RunSpatialMatcher(int argc, char** argv);
int RunTransitiveMatcher(int argc, char** argv);
int RunVocabTreeMatcher(int argc, char** argv);
int RunGeometricVerifier(int argc, char** argv);
int RunGuidedGeometricVerifier(int argc, char** argv);

}  // namespace colmap
