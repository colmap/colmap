#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointJtjnjtrDirectKernel(
        double* principal_point_njtr, unsigned int principal_point_njtr_num_alloc,
        SharedIndex* principal_point_njtr_indices, double* principal_point_jac,
        unsigned int principal_point_jac_num_alloc, double* const out_principal_point_njtr,
        unsigned int out_principal_point_njtr_num_alloc, size_t problem_size) {}

void SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointJtjnjtrDirect(
    double* principal_point_njtr, unsigned int principal_point_njtr_num_alloc,
    SharedIndex* principal_point_njtr_indices, double* principal_point_jac,
    unsigned int principal_point_jac_num_alloc, double* const out_principal_point_njtr,
    unsigned int out_principal_point_njtr_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointJtjnjtrDirectKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(
        std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointJtjnjtrDirectKernel: ") +
        cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointJtjnjtrDirectKernel<<<n_blocks, 1024,
                                                                              24576>>>(
      principal_point_njtr, principal_point_njtr_num_alloc, principal_point_njtr_indices,
      principal_point_jac, principal_point_jac_num_alloc, out_principal_point_njtr,
      out_principal_point_njtr_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPointJtj"
                                         "njtrDirectKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
