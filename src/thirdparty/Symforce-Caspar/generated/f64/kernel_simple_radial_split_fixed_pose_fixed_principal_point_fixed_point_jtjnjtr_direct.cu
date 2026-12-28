#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_split_fixed_pose_fixed_principal_point_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirectKernel(
        double* focal_and_extra_njtr, unsigned int focal_and_extra_njtr_num_alloc,
        SharedIndex* focal_and_extra_njtr_indices, double* focal_and_extra_jac,
        unsigned int focal_and_extra_jac_num_alloc, double* const out_focal_and_extra_njtr,
        unsigned int out_focal_and_extra_njtr_num_alloc, size_t problem_size) {}

void SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirect(
    double* focal_and_extra_njtr, unsigned int focal_and_extra_njtr_num_alloc,
    SharedIndex* focal_and_extra_njtr_indices, double* focal_and_extra_jac,
    unsigned int focal_and_extra_jac_num_alloc, double* const out_focal_and_extra_njtr,
    unsigned int out_focal_and_extra_njtr_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirectKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string(
            "SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointJtjnjtrDirectKernel<<<n_blocks, 1024,
                                                                               24576>>>(
      focal_and_extra_njtr, focal_and_extra_njtr_num_alloc, focal_and_extra_njtr_indices,
      focal_and_extra_jac, focal_and_extra_jac_num_alloc, out_focal_and_extra_njtr,
      out_focal_and_extra_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialSplitFixedPoseFixedPrincipalPointFixedPointJt"
                                         "jnjtrDirectKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
