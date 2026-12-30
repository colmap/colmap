# AGENTS.md — COLMAP Guide

If an optional `AGENTS.override.md` exists alongside this file, read it and follow it; its instructions take precedence over this file.
When asked to review code, commits, branches, or pull requests, read and follow `.agents/skills/colmap-review/SKILL.md`.

## Project Overview

COLMAP is a general-purpose Structure-from-Motion (SfM) and Multi-View Stereo (MVS) pipeline that reconstructs 3D models from 2D image collections. Written in C++17 with optional CUDA and HIP/ROCm GPU support. Single binary (`colmap`) with many subcommands, a Qt GUI, and Python bindings (`pycolmap`).

## Directory Structure

| Path | Description |
|------|-------------|
| CMakeLists.txt | Root build config (CMake >= 3.21, C++17) |
| cmake/CMakeHelper.cmake | COLMAP_ADD_LIBRARY / _EXECUTABLE / _TEST macros |
| cmake/FindDependencies.cmake | All dependency discovery (Eigen, Ceres, Boost, CUDA/HIP, ONNX, Qt, etc.) |
| cmake/Find*.cmake | Custom find modules |
| src/colmap/ | Primary C++ source (see Module Dependency Layers below) |
| src/pycolmap/ | pybind11 C++ bindings and binding tests (`*_test.py`) |
| src/thirdparty/ | Bundled (VLFeat, SiftGPU, PoissonRecon, LSD, Symforce-Caspar) and fetched (PoseLib, faiss) |
| python/pycolmap/ | Python package (`__init__.py`, `panorama.py`, submodules, utilities) |
| python/CMakeLists.txt | scikit-build-core build for pycolmap |
| doc/ | Sphinx/RST documentation |
| docker/ | Dockerfile + build/run scripts |
| scripts/format/ | `c++.sh` (clang-format), `python.sh` (ruff) |
| benchmark/ | Reconstruction + runtime benchmarks |
| .agents/skills/ | Agent skills (e.g., `colmap-review/SKILL.md` for code review) |
| .github/workflows/ | CI: Ubuntu, macOS, Windows, Docker, pycolmap |
| vcpkg.json | vcpkg manifest (Windows/macOS/Linux deps) |
| pyproject.toml | Python build, test, and type-check config (scikit-build-core, cibuildwheel, pytest, mypy) |
| .clang-format | C++ formatting style |
| .clang-tidy | C++ static analysis config (enforced in CI with `WarningsAsErrors`) |
| ruff.toml | Python linting/formatting config |

## Module Dependency Layers (bottom → top)

| Module | Description |
|--------|-------------|
| util/ | Threading, logging (`THROW_CHECK*`), caching, PLY I/O, CUDA/HIP/OpenGL/ONNX helpers |
| math/ | Random, polynomials, graph algorithms (cuts, union-find, spanning trees, connected components) |
| geometry/ | `Rigid3d`, `Sim3d`, essential/homography matrices, triangulation, GPS, `PosePrior` |
| sensor/ | Camera distortion models (`sensor/models/`), `Bitmap` (image I/O), `Rig`, IMU calibration, sensor specs DB |
| optim/ | RANSAC, LO-RANSAC, SPRT, samplers, support measurers, TinySolver, sparse Cholesky |
| scene/ | `Camera`, `Image`, `Frame`, `Point2D`/`3D`, `Track`, `Reconstruction`, `Database` (SQLite), `CorrespondenceGraph`, `PoseGraph` |
| feature/ | SIFT (CPU/GPU), ALIKED, LoMa, LightGlue, FlexGlue (ONNX), descriptor indexing (FAISS) (`colmap_feature_types` sits below `scene/`) |
| calibration/ | Learned single-view camera calibration (AnyCalib via ONNX) and ray fitting |
| image/ | Image undistortion, warping, image pyramids, line detection (LSD) |
| estimators/cost_functions/ | Ceres cost functors & manifolds: reprojection, Sampson, alignment, pose/camera prior, bounds, motion averaging |
| inertial/ | IMU preintegration and visual-inertial Ceres cost functions |
| estimators/solvers/ | Minimal solvers: P3P, 5-pt essential, 7/8-pt fundamental, homography, focal-length relpose (via PoseLib) |
| estimators/ | Bundle adjustment (Ceres, Caspar), absolute/relative/generalized pose, two-view geometry, triangulation, alignment, rotation averaging, global positioning, covariance |
| retrieval/ | Vocabulary tree (`VisualIndex`), inverted index, vote-and-verify |
| sfm/ | `IncrementalMapper`, `GlobalMapper`, `IncrementalTriangulator`, `ObservationManager` |
| mvs/ | PatchMatch stereo (CUDA/HIP), depth/normal maps, fusion, meshing (Poisson, Delaunay, advancing front), simplification, texture mapping |
| controllers/ | `AutomaticReconstruction`, `IncrementalPipeline`, `GlobalPipeline`, `HierarchicalPipeline`, `ImageReader`, `OptionManager` |
| ui/ | Qt GUI: `MainWindow`, `ModelViewerWidget`, OpenGL painters, config dialogs |
| exe/ | CLI command implementations (`colmap.cc` dispatcher + per-domain `.cc` files; links `ui/` when `GUI_ENABLED`) |

## Key Classes & Files

| Class/File | Location | Purpose |
|------------|----------|---------|
| Reconstruction | scene/reconstruction.h | Top-level container: cameras, rigs, images, frames, points, tracks |
| Camera | scene/camera.h | Intrinsics (focal, principal pt, distortion model) |
| Rig | sensor/rig.h | Multi-sensor rig with sensor_from_rig transforms |
| Image | scene/image.h | Exposure: name, Point2D observations, camera_id, frame_id |
| Frame | scene/frame.h | Posed rig instantiation: rig_from_world + sensor data |
| Point3D | scene/point3d.h | Triangulated 3D point: xyz, color, error, Track |
| Track | scene/track.h | List of (image_id, point2D_idx) observations |
| Database | scene/database.h | Abstract DB interface (SQLite impl in database_sqlite.h) |
| DatabaseCache | scene/database_cache.h | In-memory cache + CorrespondenceGraph |
| CorrespondenceGraph | scene/correspondence_graph.h | Feature-to-feature correspondences across images |
| PoseGraph | scene/pose_graph.h | View-graph relative poses + optional rotation covariances for global SfM |
| Rigid3d | geometry/rigid3.h | 6-DOF rigid transform (quaternion + translation) |
| Sim3d | geometry/sim3.h | 7-DOF similarity transform (Rigid3d + scale) |
| FeatureExtractor | feature/extractor.h | Abstract extractor (SIFT, ALIKED, LoMa); `Create()` and `IsSupported()` |
| FeatureMatcher | feature/matcher.h | Abstract matcher (SIFT, ALIKED, LoMa, LightGlue, FlexGlue); `Match()`, `MatchGuided()`, `IsSupported()` |
| FeatureKeypoint | feature/types.h | x, y + affine shape (a11, a12, a21, a22) |
| SingleViewCalibrator | calibration/single_view_calibrator.h | Abstract learned single-view camera calibrator (AnyCalib); `Create()` |
| ImuPreintegrator | inertial/preintegration.h | IMU preintegration (RK4 / midpoint) and covariance/bias Jacobians |
| BundleAdjuster | estimators/bundle_adjustment.h | Abstract BA; Ceres/Caspar + pose-prior impl via `CreateDefaultBundleAdjuster()` |
| BundleAdjustmentConfig | estimators/bundle_adjustment.h | What to optimize vs. hold constant |
| EstimateAbsolutePose() | estimators/pose.h | P3P RANSAC from 2D-3D correspondences |
| EstimateTwoViewGeometry() | estimators/two_view_geometry.h | Essential/fundamental/homography estimation |
| EstimateTriangulation() | estimators/triangulation.h | Robust multi-view triangulation |
| IncrementalMapper | sfm/incremental_mapper.h | Core incremental SfM engine |
| GlobalMapper | sfm/global_mapper.h | Global SfM (rotation averaging + global positioning) |
| IncrementalTriangulator | sfm/incremental_triangulator.h | Point creation, track merging/completion |
| ObservationManager | sfm/observation_manager.h | Per-image visibility stats, filtering |
| PatchMatch | mvs/patch_match.h | CPU wrapper for CUDA/HIP PatchMatch stereo |
| PatchMatchController | mvs/patch_match.h | Orchestrates multi-GPU depth estimation |
| StereoFusion | mvs/fusion.h | Fuses depth maps into 3D point cloud |
| AutomaticReconstructionController | controllers/automatic_reconstruction.h | End-to-end pipeline (extract, match, SfM, MVS) |
| IncrementalPipeline | controllers/incremental_pipeline.h | Manages incremental SfM loop + multi-model |
| GlobalPipeline | controllers/global_pipeline.h | Manages global SfM loop + multi-component models |
| OptionManager | controllers/option_manager.h | Centralized CLI/INI option parsing (extends `BaseOptionManager`) |
| Camera models | sensor/models.h (`sensor/models/`) | Umbrella header over per-family models (pinhole, radial, opencv, fisheye, eucm, spherical, etc.) and analytic Jacobians |
| Bitmap | sensor/bitmap.h | Image I/O wrapper (OpenImageIO), EXIF extraction |

CLI entry point: `exe/colmap.cc` (subcommand dispatcher).

## Build Instructions

Requires CMake >= 3.21, a C++17 compiler, Ceres >= 2.0, Boost >= 1.84 (auto-fetched via `FETCH_BOOST=ON` if system Boost is older), and Python >= 3.11 for `pycolmap`.

```bash
mkdir build && cd build
cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=../install
ninja

# No GUI, no CUDA (minimal)
cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DGUI_ENABLED=OFF -DCUDA_ENABLED=OFF

# With tests and warnings-as-errors
cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DTESTS_ENABLED=ON -DWERROR_ENABLED=ON

# Static analysis (runs .clang-tidy with WarningsAsErrors)
cmake .. -GNinja -DCMAKE_BUILD_TYPE=ClangTidy -DTESTS_ENABLED=ON -DGUI_ENABLED=OFF -DCUDA_ENABLED=OFF
```

Other useful CMake options: `-DASAN_ENABLED=ON` / `-DTSAN_ENABLED=ON` / `-DUBSAN_ENABLED=ON`, `-DHIP_ENABLED=ON` (mutually exclusive with `CUDA_ENABLED`), `-DCASPAR_ENABLED=ON` (requires CUDA arch >= 75), `-DBENCHMARK_ENABLED=ON`, `-DMVS_ENABLED=OFF`, `-DONNX_ENABLED=OFF`.

### Build pycolmap

First build and install the C++ code:

```bash
mkdir build && cd build
cmake .. -GNinja -DCMAKE_INSTALL_PREFIX=../install
ninja install
```

Then build pycolmap (from the repo root):

```bash
colmap_DIR=./install ./python/incremental_build.sh  # Fast incremental build
colmap_DIR=./install ./python/build.sh              # Clean build (slower)
```

On Unix, `GENERATE_STUBS=ON` runs `python/generate_stubs.sh` post-build to regenerate `.pyi` stubs.
If there is a local `.python-version` file, use pyenv/uv for Python commands, `pip install`, and building pycolmap.

## Testing

Follow C++ and Python build instructions above.

Run ctest from the build directory:

```bash
cd build
ctest --output-on-failure                                                               # All C++ tests
COLMAP_TEST_HEAVY=1 ctest --output-on-failure                                           # Include heavy ONNX inference tests
ctest -R "util/cache_test"                                                              # Specific test
ctest -E "(feature/sift_test)|(mvs/gpu_mat_test)|(estimators/bundle_adjustment_caspar_test)"  # Exclude GPU tests
```

Run Python tests and type checks from the repo root:

```bash
pytest                             # All Python tests (config in pyproject.toml)
mypy --package pycolmap            # Type-check generated stubs + package
mypy python benchmark doc src/pycolmap
```

- Test files (`*_test.cc`) across all modules, created via `COLMAP_ADD_TEST()` macro
- Framework: GTest/GMock with custom main (`util/gtest_main.cc`, which resets the PRNG seed before each test)
- Test utilities: `util/testing.h`, synthetic datasets (`scene/synthetic.h`), in-memory SQLite (`Database::Open(kInMemorySqliteDatabasePath)` in `scene/database_sqlite.h`), matchers (`util/eigen_matchers.h`, `geometry/rigid3_matchers.h`, `geometry/sim3_matchers.h`, `scene/reconstruction_matchers.h`)
- Expensive neural-inference tests are gated behind `COLMAP_TEST_HEAVY=1` (always enabled in CI)
- CTest names: `module/test_name` (e.g., `estimators/alignment_test`)

## Code Style & Conventions

### Naming

- Classes: `PascalCase`
- Methods/functions: `PascalCase` (e.g., `FindNextImages()`)
- Member variables: `snake_case_` (trailing underscore)
- Local variables: `snake_case`
- Constants/enums: `kPascalCase` or `UPPER_SNAKE_CASE`
- Files: `snake_case.h` / `snake_case.cc` / `snake_case_test.cc`
- Transforms: `target_from_source` (e.g., `cam_from_world`)
- Coordinates: `x_in_y` (e.g., `point3D_in_world`)

### Index and Identifier Types (util/types.h)

- Generic indexes: int, size_t
- Special identifiers: camera_t, imu_t, image_t, image_pair_t, frame_t, rig_t, point2D_t, point3D_t, sensor_t, data_t, pose_prior_t, timestamp_t

### Hash containers (util/hash_containers.h)

Use the `colmap::{Flat,Node}Hash{Map,Set}` aliases, not `std::unordered_map/set`.

- `FlatHashMap`/`FlatHashSet` — default; fastest, but invalidate element
  references/iterators on insert/erase, so no iterator-erase loops (erase by key).
- `NodeHashMap`/`NodeHashSet` — reference-stable; use when a reference/pointer/
  iterator to an element is held across a mutation of the same container (e.g.
  `Reconstruction::points3D_`).

Custom keys reuse the `std::hash` specializations / `PairHash` in `util/types.h`.
Keep `std::map`/`std::set` only when sorted iteration is required (deterministic
output, Ceres block order, `lower_bound`).

### Error Handling (util/logging.h)

- Use `THROW_CHECK*` / exceptions (not `LOG(FATAL)` or `CHECK*`) in library and worker code so `pycolmap` and the GUI can catch errors cleanly instead of aborting the process.
- Use `CHECK_OPTION*` macros in `Options::Check()` validation methods.

### License Headers

Start every new source file with a one-line SPDX header:
`// SPDX-License-Identifier: BSD-3-Clause` (C/C++/CUDA) or
`# SPDX-License-Identifier: BSD-3-Clause` (Python/CMake/shell).

### Formatting

```bash
scripts/format/c++.sh
scripts/format/python.sh
```

On non-`main` branches, both scripts format only files changed relative to `main` (pass `--all` for the full repo). They enforce the pinned versions in `pyproject.toml` (`clang-format` 23.1.3, `ruff` 0.16.10); `python.sh` runs both `ruff format` and `ruff check --fix`.

## External Dependencies

### Core

| Library | Role |
|---------|------|
| Eigen3 | Linear algebra, matrices, geometry |
| Ceres Solver | Nonlinear optimization (>= 2.0) |
| Boost | Graph algorithms, CLI options, unordered hash containers (>= 1.84; fallback via `FETCH_BOOST`) |
| OpenMP | CPU parallelization |
| glog | Structured logging |
| SQLite3 | Feature/match database |
| OpenImageIO | Image I/O and processing |
| CHOLMOD | Sparse Cholesky |
| Metis | Graph partitioning |
| PoseLib | Minimal pose solvers (default via `FETCH_POSELIB`) |
| FAISS | Fast ANN for descriptor matching (default via `FETCH_FAISS`) |

### Optional

| Library | Role | Gate |
|---------|------|------|
| CUDA | GPU PatchMatch, SiftGPU, Ceres/Caspar GPU BA, ONNX CUDA EP | CUDA_ENABLED |
| HIP / ROCm | AMD GPU PatchMatch and SiftGPU (mutually exclusive with CUDA) | HIP_ENABLED |
| Caspar | Experimental GPU-accelerated bundle adjustment (requires CUDA arch >= 75) | CASPAR_ENABLED |
| ONNX Runtime | ALIKED, LoMa, LightGlue, FlexGlue, AnyCalib neural models (default via `FETCH_ONNX`; CoreML EP on macOS) | ONNX_ENABLED |
| Qt5/6 | GUI | GUI_ENABLED |
| OpenGL/GLEW | 3D visualization, SiftGPU | OPENGL_ENABLED |
| CGAL | Delaunay & advancing-front meshing, texture mapping | CGAL_ENABLED |
| libcurl + OpenSSL / CryptoPP | Automatic model and vocabulary-tree downloads | DOWNLOAD_ENABLED |
| GTest / GMock | C++ unit tests | TESTS_ENABLED |
| Google Benchmark | C++ runtime benchmarks (`benchmark/runtime/`) | BENCHMARK_ENABLED |

### Bundled (src/thirdparty/)

| Library | Role |
|---------|------|
| VLFeat | CPU SIFT |
| SiftGPU | GPU SIFT (OpenGL/CUDA/HIP) |
| PoissonRecon | Surface reconstruction |
| LSD | Line detection (`LSD_ENABLED`) |
| Symforce-Caspar | Pre-generated CUDA kernels for Caspar GPU BA (`CASPAR_ENABLED`) |
