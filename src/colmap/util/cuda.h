// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>

namespace colmap {

int GetNumCudaDevices();

int FindBestCudaDevice();

void SetBestCudaDevice(int gpu_index);

// Returns whether the CUDA device has compute capability `major`.0 or newer,
// e.g., 8 for native bf16 arithmetic (Ampere) or 7 for fast fp16 arithmetic
// (Volta, Turing). Returns false if the device cannot be queried, e.g., for an
// invalid index or a missing driver. Always returns false for HIP builds.
bool CudaDeviceHasComputeCapability(int gpu_index, int major);

struct CudaDeviceMemory {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
};

// Free and total memory of the CUDA device, as cudaMemGetInfo reports it,
// i.e., including the memory other processes use. Leaves the calling thread's
// current device unchanged.
CudaDeviceMemory GetCudaDeviceMemory(int gpu_index);

}  // namespace colmap
