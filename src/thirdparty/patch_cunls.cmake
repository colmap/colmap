# SPDX-License-Identifier: BSD-3-Clause

# Patch fetched nvidia-isaac/cuNLS sources for native Windows MSVC compatibility:
# 1. CMakeLists.txt: use MSVC compiler flags (/utf-8, /bigobj, /Zc:__cplusplus,
#    NOMINMAX, _USE_MATH_DEFINES) instead of GCC/Clang -Wall -Wextra.
# 2. cmake/BundleStaticDeps.cmake: merge static libraries with MSVC lib.exe
#    (/OUT:...) instead of GNU ar -M MRI scripts.
# 3. cunls/linear_solver/block_tridiagonal_solver.cu: use const instead of
#    constexpr for CUDA __global__ function pointer dispatch tables (NVCC with
#    MSVC rejects taking kernel addresses in a constant expression).

if(NOT DEFINED CUNLS_SOURCE_DIR)
    message(FATAL_ERROR "CUNLS_SOURCE_DIR must be defined")
endif()

# 1. Patch CMakeLists.txt for MSVC warning/encoding flags.
set(_cunls_cmake "${CUNLS_SOURCE_DIR}/CMakeLists.txt")
if(EXISTS "${_cunls_cmake}")
    file(READ "${_cunls_cmake}" _content)
    if(NOT _content MATCHES "if\\(MSVC\\)")
        set(_anchor [[set(CUNLS_WARNING_OPTIONS
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)]])
        set(_replacement [[if(MSVC)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  set(CUNLS_WARNING_OPTIONS
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/bigobj,/Zc:__cplusplus,/Zc:preprocessor>)
  add_compile_definitions(NOMINMAX _USE_MATH_DEFINES)
else()
  set(CUNLS_WARNING_OPTIONS
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()]])
        string(REPLACE "${_anchor}" "${_replacement}" _patched "${_content}")
        if(_patched STREQUAL _content)
            message(FATAL_ERROR
                    "Failed to patch ${_cunls_cmake}: CUNLS_WARNING_OPTIONS anchor not found")
        endif()
        file(WRITE "${_cunls_cmake}" "${_patched}")
        message(STATUS "Patched cuNLS CMakeLists.txt (MSVC flags)")
    endif()
endif()

# 2. Patch cmake/BundleStaticDeps.cmake to support MSVC lib.exe archive merging.
set(_bundle_cmake "${CUNLS_SOURCE_DIR}/cmake/BundleStaticDeps.cmake")
if(EXISTS "${_bundle_cmake}")
    file(READ "${_bundle_cmake}" _content)
    if(NOT _content MATCHES "if\\(MSVC\\)")
        set(_anchor [[function(bundle_static_dependencies target)]])
        set(_replacement [[function(bundle_static_dependencies target)
  if(MSVC)
    set(inputs "$<TARGET_FILE:${target}>")
    foreach(dep IN LISTS ARGN)
      list(APPEND inputs "$<TARGET_FILE:${dep}>")
    endforeach()
    set(merged "$<TARGET_FILE_DIR:${target}>/${target}_merged.lib")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND "${CMAKE_AR}" /NOLOGO "/OUT:${merged}" ${inputs}
      COMMAND "${CMAKE_COMMAND}" -E rename "${merged}" "$<TARGET_FILE:${target}>"
      VERBATIM)
    return()
  endif()]])
        string(REPLACE "${_anchor}" "${_replacement}" _patched "${_content}")
        if(_patched STREQUAL _content)
            message(FATAL_ERROR
                    "Failed to patch ${_bundle_cmake}: bundle_static_dependencies anchor not found")
        endif()
        file(WRITE "${_bundle_cmake}" "${_patched}")
        message(STATUS "Patched cuNLS BundleStaticDeps.cmake (MSVC lib.exe)")
    endif()
endif()

# 3. Patch block_tridiagonal_solver.cu dispatch tables for NVCC+MSVC.
set(_bt_cu "${CUNLS_SOURCE_DIR}/cunls/linear_solver/block_tridiagonal_solver.cu")
if(EXISTS "${_bt_cu}")
    file(READ "${_bt_cu}" _content)
    set(_patched "${_content}")
    string(REPLACE
        "constexpr auto kSolveKernels = MakeSolveKernelTable"
        "const auto kSolveKernels = MakeSolveKernelTable"
        _patched "${_patched}")
    string(REPLACE
        "constexpr auto kPackedKernels = MakePackedKernelTable"
        "const auto kPackedKernels = MakePackedKernelTable"
        _patched "${_patched}")
    string(REPLACE
        "constexpr auto kKernels = MakeKernelTable"
        "const auto kKernels = MakeKernelTable"
        _patched "${_patched}")
    if(NOT _patched STREQUAL _content)
        file(WRITE "${_bt_cu}" "${_patched}")
        message(STATUS "Patched cuNLS block_tridiagonal_solver.cu (MSVC kernel tables)")
    endif()
endif()

# 4. Patch ba_hessian_vector_product.cu: rename local variable `small` to avoid
#    collision with Windows <rpcndr.h>'s `#define small char`.
set(_ba_hvp_cu "${CUNLS_SOURCE_DIR}/cunls/linear_solver/ba_hessian_vector_product.cu")
if(EXISTS "${_ba_hvp_cu}")
    file(READ "${_ba_hvp_cu}" _content)
    set(_patched "${_content}")
    string(REPLACE "const float small = ldexpf(1.f, 23 - S);"
                   "const float min_normal = ldexpf(1.f, 23 - S);"
                   _patched "${_patched}")
    string(REPLACE "fabsf(v) >= small" "fabsf(v) >= min_normal" _patched "${_patched}")
    string(REPLACE "fabsf(y[i]) >= small" "fabsf(y[i]) >= min_normal" _patched "${_patched}")
    if(NOT _patched STREQUAL _content)
        file(WRITE "${_ba_hvp_cu}" "${_patched}")
        message(STATUS "Patched cuNLS ba_hessian_vector_product.cu (Windows small macro)")
    endif()
endif()
