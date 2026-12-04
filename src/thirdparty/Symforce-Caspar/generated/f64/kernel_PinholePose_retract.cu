#include <stdexcept>
#include <string>

#include <cooperative_groups.h>
#include <cooperative_groups/details/partitioning.h>
#include <cooperative_groups/memcpy_async.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime.h>

#include "kernel_PinholePose_retract.h"
#include "memops.cuh"

namespace cg = cooperative_groups;

namespace caspar {

__global__ void __launch_bounds__(1024, 1)
    PinholePoseRetractKernel(double* PinholePose, unsigned int PinholePose_num_alloc, double* delta,
                             unsigned int delta_num_alloc, double* out_PinholePose_retracted,
                             unsigned int out_PinholePose_retracted_num_alloc,
                             size_t problem_size) {
  const int global_thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

  double r0 = 0, r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0, r6 = 0, r7 = 0, r8 = 0, r9 = 0, r10 = 0,
         r11 = 0, r12 = 0, r13 = 0, r14 = 0;

  if (global_thread_idx < problem_size) {
    ReadIdx2<1024, double, double, double2>(PinholePose, 0 * PinholePose_num_alloc,
                                            global_thread_idx, r0, r1);
    r2 = 5.00000000000000000e-01;
    r3 = 1.00000000000000008e-30;
    ReadIdx2<1024, double, double, double2>(delta, 0 * delta_num_alloc, global_thread_idx, r4, r5);
    r3 = fma(r4, r4, r3);
    ReadIdx2<1024, double, double, double2>(delta, 2 * delta_num_alloc, global_thread_idx, r6, r7);
    r3 = fma(r6, r6, r3);
    r3 = fma(r5, r5, r3);
    r8 = sqrt(r3);
    r8 = r2 * r8;
    r2 = cos(r8);
    ReadIdx2<1024, double, double, double2>(PinholePose, 2 * PinholePose_num_alloc,
                                            global_thread_idx, r9, r10);
    r8 = sin(r8);
    r3 = rsqrt(r3);
    r3 = r8 * r3;
    r4 = r4 * r3;
    r8 = fma(r10, r4, r0 * r2);
    r11 = r9 * r5;
    r12 = -1.00000000000000000e+00;
    r11 = r11 * r12;
    r8 = fma(r3, r11, r8);
    r13 = r1 * r6;
    r8 = fma(r3, r13, r8);
    r13 = fma(r9, r4, r1 * r2);
    r11 = r10 * r5;
    r13 = fma(r3, r11, r13);
    r14 = r0 * r6;
    r14 = r14 * r12;
    r13 = fma(r3, r14, r13);
    WriteIdx2<1024, double, double, double2>(out_PinholePose_retracted,
                                             0 * out_PinholePose_retracted_num_alloc,
                                             global_thread_idx, r8, r13);
    r13 = r1 * r5;
    r13 = fma(r3, r13, r0 * r4);
    r8 = r9 * r6;
    r13 = fma(r3, r8, r13);
    r13 = fma(r12, r13, r10 * r2);
    r8 = r1 * r12;
    r8 = fma(r4, r8, r9 * r2);
    r2 = r0 * r5;
    r8 = fma(r3, r2, r8);
    r4 = r10 * r6;
    r8 = fma(r3, r4, r8);
    WriteIdx2<1024, double, double, double2>(out_PinholePose_retracted,
                                             2 * out_PinholePose_retracted_num_alloc,
                                             global_thread_idx, r8, r13);
    ReadIdx2<1024, double, double, double2>(PinholePose, 4 * PinholePose_num_alloc,
                                            global_thread_idx, r13, r8);
    r7 = r13 + r7;
    ReadIdx2<1024, double, double, double2>(delta, 4 * delta_num_alloc, global_thread_idx, r13, r4);
    r13 = r8 + r13;
    WriteIdx2<1024, double, double, double2>(out_PinholePose_retracted,
                                             4 * out_PinholePose_retracted_num_alloc,
                                             global_thread_idx, r7, r13);
    ReadIdx1<1024, double, double, double>(PinholePose, 6 * PinholePose_num_alloc,
                                           global_thread_idx, r13);
    r4 = r13 + r4;
    WriteIdx1<1024, double, double, double>(
        out_PinholePose_retracted, 6 * out_PinholePose_retracted_num_alloc, global_thread_idx, r4);
  };
}

void PinholePoseRetract(double* PinholePose, unsigned int PinholePose_num_alloc, double* delta,
                        unsigned int delta_num_alloc, double* out_PinholePose_retracted,
                        unsigned int out_PinholePose_retracted_num_alloc, size_t problem_size) {
  if (problem_size == 0) {
    return;
  }

  const int n_blocks = (problem_size + 1024 - 1) / 1024;
  PinholePoseRetractKernel<<<n_blocks, 1024, 0>>>(
      PinholePose, PinholePose_num_alloc, delta, delta_num_alloc, out_PinholePose_retracted,
      out_PinholePose_retracted_num_alloc, problem_size);
  // A launch that fails (e.g. from exceeding shared memory or register limits) otherwise leaves its
  // outputs untouched without any error.
  const cudaError_t launch_error = cudaGetLastError();
  if (launch_error != cudaSuccess) {
    throw std::runtime_error(std::string("PinholePoseRetractKernel launch failed: ") +
                             cudaGetErrorString(launch_error));
  }
}

}  // namespace caspar
