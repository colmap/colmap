# AGENTS.md — COLMAP Guide

If `AGENTS.override.md` exists alongside this file, follow it (it takes precedence).
When reviewing code, commits, branches, or PRs, follow `.agents/skills/colmap-review/SKILL.md`.

COLMAP is a C++17 Structure-from-Motion (SfM) and Multi-View Stereo (MVS) pipeline with optional CUDA and HIP/ROCm GPU support, a `colmap` CLI binary (`src/colmap/exe/colmap.cc`), a Qt GUI, and `pycolmap` Python bindings.

## Layout

- `src/colmap/` — C++ library, CLI, GUI (layers below); `src/thirdparty/` — bundled (VLFeat, SiftGPU, PoissonRecon, LSD, Symforce-Caspar) and fetched (PoseLib, faiss).
- `src/pycolmap/` — pybind11 bindings and binding tests (`*_test.py`); `python/` — `pycolmap` package, build/stub scripts, `CMakeLists.txt`.
- `cmake/` — `CMakeHelper.cmake` (`COLMAP_ADD_{LIBRARY,EXECUTABLE,TEST}`), `FindDependencies.cmake`, `Find*.cmake`.
- `benchmark/` — reconstruction and C++ runtime benchmarks; `scripts/format/` — `c++.sh`, `python.sh`.

## Module Dependency Layers (`src/colmap/`, bottom → top)

- `util/` — threading, logging (`THROW_CHECK*`), caching, PLY I/O, CUDA/HIP/OpenGL/ONNX helpers
- `math/` — random, polynomials, graph algorithms (cuts, union-find, spanning trees, connected components)
- `geometry/` — `Rigid3d`, `Sim3d`, essential/homography matrices, triangulation, GPS, `PosePrior`
- `sensor/` — camera models (`models.h` umbrella over `models/` + analytic Jacobians), `Bitmap` (OIIO/EXIF), `Rig`, IMU calibration, sensor specs DB
- `optim/` — RANSAC, LO-RANSAC, SPRT, samplers, support measurers, TinySolver, sparse Cholesky
- `scene/` — `Camera`, `Image`, `Frame`, `Point2D`/`3D`, `Track`, `Reconstruction`, `Database` (SQLite in `database_sqlite.h`), `DatabaseCache`, `CorrespondenceGraph`, `PoseGraph`
- `feature/` — SIFT (CPU/GPU), ALIKED, LoMa, LightGlue, FlexGlue (ONNX), FAISS index (`FeatureExtractor`/`FeatureMatcher` with `Create()`/`IsSupported()`; `colmap_feature_types` sits below `scene/`)
- `calibration/` — learned single-view calibration (`SingleViewCalibrator` / AnyCalib via ONNX), ray fitting
- `image/` — undistortion, warping, image pyramids, line detection (LSD)
- `estimators/cost_functions/` — Ceres cost functors & manifolds (reprojection, Sampson, alignment, pose/camera prior, bounds, motion averaging)
- `inertial/` — `ImuPreintegrator` and visual-inertial Ceres cost functions
- `estimators/solvers/` — minimal solvers: P3P, 5-pt essential, 7/8-pt fundamental, homography, focal-length relpose (via PoseLib)
- `estimators/` — `BundleAdjuster` (Ceres/Caspar + pose-prior via `CreateDefaultBundleAdjuster()`), absolute/relative/generalized pose, two-view geometry, triangulation, alignment, rotation averaging, global positioning, covariance
- `retrieval/` — vocabulary tree (`VisualIndex`), inverted index, vote-and-verify
- `sfm/` — `IncrementalMapper`, `GlobalMapper`, `IncrementalTriangulator`, `ObservationManager`
- `mvs/` — `PatchMatch` (CUDA/HIP), depth/normal maps, `StereoFusion`, meshing (Poisson, Delaunay, advancing front), simplification, texture mapping
- `controllers/` — `AutomaticReconstructionController`, `IncrementalPipeline`, `GlobalPipeline`, `HierarchicalPipeline`, `ImageReader`, `OptionManager` (`BaseOptionManager`)
- `ui/` — Qt GUI (`MainWindow`, `ModelViewerWidget`, OpenGL painters, dialogs)
- `exe/` — CLI subcommands (`colmap.cc` dispatcher; links `ui/` when `GUI_ENABLED`)

## Build & Dependencies

Requires CMake >= 3.21, C++17, Ceres >= 2.0, Boost >= 1.84 (auto-fetched via `FETCH_BOOST=ON` if older), OpenMP, and Python >= 3.11 for `pycolmap`; PoseLib, FAISS, and ONNX Runtime are fetched by default (`FETCH_*`). Full dependency list is in `cmake/FindDependencies.cmake` and `vcpkg.json`.

Key CMake gates (C++ `#ifdef` macros add `COLMAP_`, plus `COLMAP_GPU_ENABLED`/`COLMAP_COREML_ENABLED`; `CASPAR_ENABLED` has no prefix): `CUDA_ENABLED` / `HIP_ENABLED` (mutually exclusive), `CASPAR_ENABLED` (CUDA only, compute capability >= 7.0, numeric `CMAKE_CUDA_ARCHITECTURES` entries >= 70), `ONNX_ENABLED`, `GUI_ENABLED`, `MVS_ENABLED`, `CGAL_ENABLED`, `TESTS_ENABLED`, `BENCHMARK_ENABLED`, `WERROR_ENABLED`, `{ASAN,TSAN,UBSAN}_ENABLED`.

```bash
# C++ build (-DCMAKE_BUILD_TYPE=ClangTidy runs .clang-tidy with WarningsAsErrors)
cmake -B build -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=./install -DTESTS_ENABLED=ON
ninja -C build            # ninja -C build install before pycolmap

# pycolmap (from repo root; if .python-version exists, use pyenv/uv)
colmap_DIR="$PWD/install/share/colmap" ./python/incremental_build.sh
```

On Unix, `GENERATE_STUBS=ON` runs `python/generate_stubs.sh` post-build to update `.pyi` stubs.

## Testing

```bash
ctest --test-dir build --output-on-failure          # C++ tests (CTest name: module/test_name)
COLMAP_TEST_HEAVY=1 ctest --test-dir build --output-on-failure  # include heavy ONNX tests (always on in CI)
ctest --test-dir build -R "util/cache_test"         # single test
ctest --test-dir build -E "(feature/sift_test)|(mvs/gpu_mat_test)|(estimators/bundle_adjustment_caspar_test)"  # omit these suites, including CPU SIFT tests

pytest                                              # Python tests (from repo root)
mypy --package pycolmap && mypy python benchmark doc src/pycolmap
```

- For CPU-only testing, configure with `-DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DCUDA_ENABLED=OFF -DHIP_ENABLED=OFF -DONNX_ENABLED=OFF`.
- C++ tests (`*_test.cc`, `COLMAP_ADD_TEST()`) use GTest/GMock with `util/gtest_main.cc` (resets PRNG seed before each test).
- Reuse helpers: `util/testing.h`, `scene/synthetic.h`, `Database::Open(kInMemorySqliteDatabasePath)` (`scene/database_sqlite.h`), and matchers in `util/eigen_matchers.h`, `geometry/{rigid3,sim3}_matchers.h`, `scene/reconstruction_matchers.h`.

## Code Style & Conventions

- **Naming**: `PascalCase` types/functions, `snake_case_` members, `snake_case` locals and files (`*.h`/`*.cc`/`*_test.cc`), `kPascalCase`/`UPPER_SNAKE_CASE` constants/enums, `target_from_source` transforms (`cam_from_world`), `x_in_y` coordinates (`point3D_in_world`).
- **Strong IDs (`util/types.h`)**: `camera_t`, `imu_t`, `image_t`, `image_pair_t`, `frame_t`, `rig_t`, `point2D_t`, `point3D_t`, `sensor_t`, `data_t`, `pose_prior_t`, `timestamp_t` (generic indexes: `int`, `size_t`).
- **Hash containers (`util/hash_containers.h`)**: Use `colmap::FlatHash{Map,Set}` by default, never `std::unordered_{map,set}`. Flat containers can invalidate refs/iterators on rehash or erase — erase by key, not iterator loops. Use `colmap::NodeHash{Map,Set}` when element refs/pointers must survive mutations (e.g., `Reconstruction::points3D_`). Keep `std::{map,set}` only when sorted order is required (determinism, Ceres block order, `lower_bound`). Reuse `std::hash` / `PairHash` in `util/types.h`.
- **Error handling (`util/logging.h`)**: Use `THROW_CHECK*` / exceptions (not `LOG(FATAL)`/`CHECK*`) in library and worker code so `pycolmap`/GUI catch errors cleanly; use `CHECK_OPTION*` in `Options::Check()`.
- **License headers**: Start every new file with `// SPDX-License-Identifier: BSD-3-Clause` (C/C++/CUDA) or `# SPDX-License-Identifier: BSD-3-Clause` (Python/CMake/shell).
- **Formatting**: Run `scripts/format/c++.sh` and `scripts/format/python.sh`. On `main` or with `--all`, the scripts format all eligible tracked files. Otherwise they select changes since `git merge-base main HEAD`. Both modes include staged files and can rewrite local edits. The scripts check `clang-format` 23.1.3 and `ruff` 0.16.10. `python.sh` also runs `ruff check --fix`.
