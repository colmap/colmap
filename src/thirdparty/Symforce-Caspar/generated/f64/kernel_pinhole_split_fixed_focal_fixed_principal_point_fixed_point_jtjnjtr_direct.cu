#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_pinhole_split_fixed_focal_fixed_principal_point_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholeSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirectKernel(
        double* pose_njtr, unsigned int pose_njtr_num_alloc, SharedIndex* pose_njtr_indices,
        double* pose_jac, unsigned int pose_jac_num_alloc, double* const out_pose_njtr,
        unsigned int out_pose_njtr_num_alloc, size_t problem_size) {}

void PinholeSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirect(
    double* pose_njtr, unsigned int pose_njtr_num_alloc, SharedIndex* pose_njtr_indices,
    double* pose_jac, unsigned int pose_jac_num_alloc, double* const out_pose_njtr,
    unsigned int out_pose_njtr_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error =
      cudaFuncSetAttribute(PinholeSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirectKernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("PinholeSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  PinholeSplitFixedFocalFixedPrincipalPointFixedPointJtjnjtrDirectKernel<<<n_blocks, 1024, 24576>>>(
      pose_njtr, pose_njtr_num_alloc, pose_njtr_indices, pose_jac, pose_jac_num_alloc,
      out_pose_njtr, out_pose_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholeSplitFixedFocalFixedPrincipalPointFixedPointJtjnjt"
                                         "rDirectKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
