// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/feature/index.h"

#include <memory>

namespace colmap {

// Returns true if a Metal device is available for descriptor indexing.
bool IsMetalFeatureDescriptorIndexAvailable();

// Creates an exact nearest-neighbor descriptor index that runs on the GPU
// through Metal. The index computes the squared L2 distances between all query
// and database descriptors, so it is a drop-in replacement for the flat FAISS
// index used for small descriptor sets.
std::unique_ptr<FeatureDescriptorIndex> CreateMetalFeatureDescriptorIndex(
    int num_threads = 1);

}  // namespace colmap
