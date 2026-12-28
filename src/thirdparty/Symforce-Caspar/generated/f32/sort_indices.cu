/* ----------------------------------------------------------------------------
 * SymForce - Copyright 2025, Skydio, Inc.
 * This source code is under the Apache 2.0 license found in the LICENSE file.
 * ---------------------------------------------------------------------------- */

#include <cub/cub.cuh>

#include "solver_tools.h"
#include "sort_indices.h"

namespace {

__global__ void Arange(uint* values, size_t problem_size) {
  const uint global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (global_thread_idx >= problem_size) {
    return;
  }
  values[global_thread_idx] = global_thread_idx;
}

__global__ void TargetFromArgsort(uint* argsort, uint* target, size_t problem_size) {
  const uint global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (global_thread_idx >= problem_size) {
    return;
  }
  target[argsort[global_thread_idx]] = global_thread_idx;
}

}  // namespace

namespace caspar {

size_t SortIndicesGetTmpNbytes(size_t problem_size) {
  size_t tmp_storage_bytes = 0;
  CASPAR_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tmp_storage_bytes, (uint*)nullptr,
                                                    (uint*)nullptr, (uint*)nullptr, (uint*)nullptr,
                                                    (uint)problem_size));
  return tmp_storage_bytes;
}

void SortIndices(void* tmp_storage, size_t tmp_storage_bytes, const uint* keys_in, uint* sorted_out,
                 uint* target_out, uint* argsort_out, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }
  const size_t grid_size = (problem_size + 1023) / 1024;
  Arange<<<grid_size, 1024>>>(target_out, problem_size);
  CASPAR_CUDA_CHECK(cudaGetLastError());
  CASPAR_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(tmp_storage, tmp_storage_bytes, keys_in,
                                                    sorted_out, target_out, argsort_out,
                                                    (uint)problem_size));
  TargetFromArgsort<<<grid_size, 1024>>>(argsort_out, target_out, problem_size);
  CASPAR_CUDA_CHECK(cudaGetLastError());
}

size_t SortKeysGetTmpNbytes(size_t problem_size) {
  size_t tmp_storage_bytes = 0;
  CASPAR_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, tmp_storage_bytes, (uint*)nullptr,
                                                   (uint*)nullptr, (uint)problem_size));
  return tmp_storage_bytes;
}

void SortKeys(void* tmp_storage, size_t tmp_storage_bytes, const uint* keys_in, uint* sorted_out,
              size_t problem_size) {
  CASPAR_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(tmp_storage, tmp_storage_bytes, keys_in,
                                                   sorted_out, (uint)problem_size));
}

__global__ void SelectIndexKernel(const uint* const input, const uint* const selections,
                                  uint* const output, size_t problem_size) {
  const uint global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (global_thread_idx >= problem_size) {
    return;
  }
  output[global_thread_idx] = input[selections[global_thread_idx]];
}

void SelectIndex(const uint* const input, const uint* const selections, uint* const output,
                 size_t problem_size) {
  if (problem_size == 0) {
    return;
  }
  const size_t grid_size = (problem_size + 1023) / 1024;
  SelectIndexKernel<<<grid_size, 1024>>>(input, selections, output, problem_size);
  CASPAR_CUDA_CHECK(cudaGetLastError());
}

}  // namespace caspar
