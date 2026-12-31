// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <string>
#include <vector>

namespace colmap::cunls_solver {

// The CUDA translation unit does not need COLMAP's host scene dependencies.
// All indices are local to this solve, with one Camera per shared calibration.
struct Pose {
  // Row-major 3x4 cam_from_world, with independent translation constraints
  // so that BA can hold the scale gauge fixed.
  std::array<double, 12> matrix{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
  bool refine_rotation = true;
  std::array<bool, 3> refine_translation{true, true, true};
};

struct Camera {
  std::array<double, 4> params{};  // SIMPLE_RADIAL: f, cx, cy, k.
  std::array<bool, 4> refine{};
};

struct Point {
  std::array<double, 3> xyz{};
  bool fixed = false;
};

struct Observation {
  int pose;
  int camera;
  int point;
  double x;
  double y;
};

struct Scene {
  std::vector<Pose> poses;
  std::vector<Camera> cameras;
  std::vector<Point> points;
  std::vector<Observation> observations;
};

struct SolveOptions {
  int device = 0;
  int max_iterations = 50;
  double extra_params_weight = 0;
};

struct SolveResult {
  bool success = false;
  bool converged = false;
  std::string message;
  int iterations = 0;
  double initial_cost = 0;
  double final_cost = 0;
};

// On failure, leaves the input scene untouched. The caller checks the
// candidate in double precision before accepting it into the reconstruction.
SolveResult Solve(const SolveOptions& options, Scene& scene);

}  // namespace colmap::cunls_solver
