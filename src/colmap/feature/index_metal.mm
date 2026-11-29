// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/feature/index_metal.h"

#include "colmap/util/logging.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

namespace colmap {
namespace {

// One thread per query descriptor. Each thread scans all database descriptors
// and keeps the k best matches in a small sorted array. The descriptor
// dimensions of all COLMAP feature types are multiples of four, so the inner
// loop uses float4 loads.
constexpr const char* kShaderSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void matchDescriptors(
    device const float* db [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device int* out_indices [[buffer(2)]],
    device float* out_dists [[buffer(3)]],
    constant int& num_db [[buffer(4)]],
    constant int& num_query [[buffer(5)]],
    constant int& dim [[buffer(6)]],
    constant int& k [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= (uint)num_query) {
    return;
  }

  const device float* q = query + gid * dim;
  float best_dists[8];
  int best_idxs[8];
  for (int i = 0; i < k; ++i) {
    best_dists[i] = INFINITY;
    best_idxs[i] = -1;
  }

  for (int j = 0; j < num_db; ++j) {
    const device float* d = db + j * dim;
    float dist = 0.0f;
    int c = 0;
    for (; c + 4 <= dim; c += 4) {
      const float4 a = *(const device float4*)(q + c);
      const float4 b = *(const device float4*)(d + c);
      const float4 diff = a - b;
      dist += dot(diff, diff);
    }
    for (; c < dim; ++c) {
      const float diff = q[c] - d[c];
      dist += diff * diff;
    }

    if (dist < best_dists[k - 1]) {
      int pos = k - 1;
      while (pos > 0 && dist < best_dists[pos - 1]) {
        best_dists[pos] = best_dists[pos - 1];
        best_idxs[pos] = best_idxs[pos - 1];
        --pos;
      }
      best_dists[pos] = dist;
      best_idxs[pos] = j;
    }
  }

  for (int i = 0; i < k; ++i) {
    out_indices[gid * k + i] = best_idxs[i];
    out_dists[gid * k + i] = best_dists[i];
  }
}
)";

class MetalFeatureDescriptorIndex : public FeatureDescriptorIndex {
 public:
  explicit MetalFeatureDescriptorIndex(int /*num_threads*/) {}

  void Build(const FeatureDescriptorsFloat& descriptors) override {
    type_ = descriptors.type;
    dim_ = static_cast<int>(descriptors.data.cols());
    num_db_ = static_cast<int>(descriptors.data.rows());
    db_buffer_ = nil;
    if (num_db_ == 0) {
      return;
    }
    if (!EnsureInitialized()) {
      LOG(ERROR) << "Failed to initialize the Metal descriptor index";
      num_db_ = 0;
      return;
    }
    db_buffer_ = [device_ newBufferWithBytes:descriptors.data.data()
                                      length:num_db_ * dim_ * sizeof(float)
                                     options:MTLResourceStorageModeShared];
    if (db_buffer_ == nil) {
      LOG(ERROR) << "Failed to allocate the Metal descriptor buffer";
      num_db_ = 0;
    }
  }

  void Search(int num_neighbors,
              const FeatureDescriptorsFloat& query_descriptors,
              Eigen::RowMajorMatrixXi& indices,
              Eigen::RowMajorMatrixXf& l2_dists) const override {
    THROW_CHECK_EQ(query_descriptors.type, type_);

    if (num_neighbors <= 0 || num_db_ == 0 || pipeline_ == nil) {
      indices.resize(0, 0);
      l2_dists.resize(0, 0);
      return;
    }

    THROW_CHECK_EQ(query_descriptors.data.cols(), dim_);
    THROW_CHECK_LE(num_neighbors, 8)
        << "The Metal descriptor index supports at most 8 neighbors";

    const int num_query = static_cast<int>(query_descriptors.data.rows());
    if (num_query == 0) {
      indices.resize(0, 0);
      l2_dists.resize(0, 0);
      return;
    }

    const int k = std::min(num_neighbors, num_db_);
    const size_t query_bytes =
        static_cast<size_t>(num_query) * dim_ * sizeof(float);
    const size_t output_bytes = static_cast<size_t>(num_query) * k * sizeof(int);

    id<MTLBuffer> query_buffer =
        [device_ newBufferWithBytes:query_descriptors.data.data()
                             length:query_bytes
                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> indices_buffer =
        [device_ newBufferWithLength:output_bytes
                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> dists_buffer =
        [device_ newBufferWithLength:output_bytes
                             options:MTLResourceStorageModeShared];
    if (query_buffer == nil || indices_buffer == nil || dists_buffer == nil) {
      LOG(ERROR) << "Failed to allocate Metal descriptor search buffers";
      indices.resize(0, 0);
      l2_dists.resize(0, 0);
      return;
    }

    id<MTLCommandBuffer> command_buffer = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:pipeline_];
    [encoder setBuffer:db_buffer_ offset:0 atIndex:0];
    [encoder setBuffer:query_buffer offset:0 atIndex:1];
    [encoder setBuffer:indices_buffer offset:0 atIndex:2];
    [encoder setBuffer:dists_buffer offset:0 atIndex:3];
    [encoder setBytes:&num_db_ length:sizeof(int) atIndex:4];
    [encoder setBytes:&num_query length:sizeof(int) atIndex:5];
    [encoder setBytes:&dim_ length:sizeof(int) atIndex:6];
    [encoder setBytes:&k length:sizeof(int) atIndex:7];

    NSUInteger thread_group_size = pipeline_.maxTotalThreadsPerThreadgroup;
    if (thread_group_size > 64) {
      thread_group_size = 64;
    }
    [encoder dispatchThreads:MTLSizeMake(num_query, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(thread_group_size, 1, 1)];
    [encoder endEncoding];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];

    indices.resize(num_query, k);
    l2_dists.resize(num_query, k);
    std::memcpy(indices.data(), indices_buffer.contents, output_bytes);
    std::memcpy(l2_dists.data(), dists_buffer.contents, output_bytes);
  }

 private:
  bool EnsureInitialized() {
    if (pipeline_ != nil) {
      return true;
    }
    device_ = MTLCreateSystemDefaultDevice();
    if (device_ == nil) {
      return false;
    }
    queue_ = [device_ newCommandQueue];
    if (queue_ == nil) {
      return false;
    }

    NSError* error = nil;
    id<MTLLibrary> library = [device_
        newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                     options:nil
                       error:&error];
    if (library == nil) {
      LOG(ERROR) << "Failed to compile the Metal descriptor index shader: "
                 << [[error localizedDescription] UTF8String];
      return false;
    }
    id<MTLFunction> function =
        [library newFunctionWithName:@"matchDescriptors"];
    if (function == nil) {
      LOG(ERROR) << "Failed to find the Metal descriptor index kernel";
      return false;
    }
    pipeline_ = [device_ newComputePipelineStateWithFunction:function
                                                       error:&error];
    if (pipeline_ == nil) {
      LOG(ERROR) << "Failed to create the Metal descriptor index pipeline: "
                 << [[error localizedDescription] UTF8String];
      return false;
    }
    return true;
  }

  FeatureExtractorType type_ = FeatureExtractorType::UNDEFINED;
  int dim_ = 0;
  int num_db_ = 0;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLComputePipelineState> pipeline_ = nil;
  id<MTLBuffer> db_buffer_ = nil;
};

}  // namespace

bool IsMetalFeatureDescriptorIndexAvailable() {
  static const bool available = MTLCreateSystemDefaultDevice() != nil;
  return available;
}

std::unique_ptr<FeatureDescriptorIndex> CreateMetalFeatureDescriptorIndex(
    int num_threads) {
  LOG_FIRST_N(INFO, 1) << "Creating Metal feature descriptor index";
  return std::make_unique<MetalFeatureDescriptorIndex>(num_threads);
}

}  // namespace colmap
