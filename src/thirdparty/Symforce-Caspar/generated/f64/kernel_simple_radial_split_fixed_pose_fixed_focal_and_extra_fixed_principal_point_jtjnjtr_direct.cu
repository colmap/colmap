#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_simple_radial_split_fixed_pose_fixed_focal_and_extra_fixed_principal_point_jtjnjtr_direct.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointJtjnjtrDirectKernel(
        double* point_njtr, unsigned int point_njtr_num_alloc, SharedIndex* point_njtr_indices,
        double* point_jac, unsigned int point_jac_num_alloc, double* const out_point_njtr,
        unsigned int out_point_njtr_num_alloc, size_t problem_size) {}

void SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointJtjnjtrDirect(
    double* point_njtr, unsigned int point_njtr_num_alloc, SharedIndex* point_njtr_indices,
    double* point_jac, unsigned int point_jac_num_alloc, double* const out_point_njtr,
    unsigned int out_point_njtr_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  // Kernels using more than 48 KB of shared memory per block must opt in.
  static const cudaError_t attribute_error = cudaFuncSetAttribute(
      SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointJtjnjtrDirectKernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 24576);
  if (attribute_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipa"
                                         "lPointJtjnjtrDirectKernel: ") +
                             cudaGetErrorString(attribute_error));
  }
  SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipalPointJtjnjtrDirectKernel<<<
      n_blocks, 1024, 24576>>>(point_njtr, point_njtr_num_alloc, point_njtr_indices, point_jac,
                               point_jac_num_alloc, out_point_njtr, out_point_njtr_num_alloc,
                               problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("SimpleRadialSplitFixedPoseFixedFocalAndExtraFixedPrincipa"
                                         "lPointJtjnjtrDirectKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
