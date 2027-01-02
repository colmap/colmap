set(FOLDER_NAME "thirdparty")

# Only show moderate warnings for external library code.
if(IS_MSVC)
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "/Wall" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REGEX REPLACE "/Wall" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
elseif(IS_GNU OR IS_CLANG)
    string(REGEX REPLACE "-Wall" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "-Wall" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

if(IS_MSVC)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /W0")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W0")
elseif(IS_GNU OR IS_CLANG)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -w")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -w")
endif()

set(CLANG_TIDY_EXE_TEMP ${CLANG_TIDY_EXE})
set(CLANG_TIDY_EXE "")
if(LSD_ENABLED)
    add_subdirectory(LSD)
endif()
add_subdirectory(PoissonRecon)
if(GPU_ENABLED)
    add_subdirectory(SiftGPU)
endif()
add_subdirectory(VLFeat)

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
    set(_fetch_content_declare_args "SYSTEM" "EXCLUDE_FROM_ALL")
endif()

if(FETCH_POSELIB)
    include(FetchContent)
    FetchContent_Declare(poselib
        URL https://github.com/PoseLib/PoseLib/archive/1bb8881f08e68f0b3d9b2ecc411fc15e7766ef1b.zip
        URL_HASH SHA256=ee46322581c7901fe24e91434eeec27163f820d481cba5faa43d37651fabc8e8
        ${_fetch_content_declare_args}
    )
    message(STATUS "Configuring PoseLib...")
    set(MARCH_NATIVE OFF CACHE BOOL "")
    FetchContent_MakeAvailable(poselib)
    # Rename PoseLib's benchmark folder to avoid conflict with Google Benchmark's
    # benchmark/benchmark.h header (PoseLib exposes its entire source dir as include path)
    if(EXISTS "${poselib_SOURCE_DIR}/benchmark")
        file(RENAME "${poselib_SOURCE_DIR}/benchmark" "${poselib_SOURCE_DIR}/poselib_benchmark")
    endif()
    message(STATUS "Configuring PoseLib... done")
endif()

if(FETCH_FAISS)
    include(FetchContent)
    FetchContent_Declare(faiss
        URL https://github.com/facebookresearch/faiss/archive/refs/tags/v1.16.1.zip
        URL_HASH SHA256=2f103b0e3532097c8d2de134e782025cc57868415588a06dcbba438ba1af6e02
        ${_fetch_content_declare_args}
    )
    message(STATUS "Configuring faiss...")
    # Use dynamic dispatch (dd) to automatically select the highest SIMD
    # instruction set supported by the target machine (e.g., AVX2, AVX512).
    # Supported on all platforms including MSVC since faiss v1.15
    # (per-file /arch flags in the dd block of faiss/CMakeLists.txt).
    set(FAISS_OPT_LEVEL dd)
    set(FAISS_ENABLE_GPU OFF)
    set(FAISS_ENABLE_PYTHON OFF)
    set(FAISS_ENABLE_MKL OFF)
    set(BUILD_TESTING OFF)
    FetchContent_MakeAvailable(faiss)
    set(FAISS_SOURCE_DIR "${faiss_SOURCE_DIR}")
    include("${CMAKE_CURRENT_SOURCE_DIR}/patch_faiss.cmake")
    unset(FAISS_SOURCE_DIR)
    # faiss dynamic dispatch unconditionally compiles AVX512 sources, some of
    # which need newer compilers than our minimum (GCC 10, used for CUDA builds
    # on Ubuntu 22.04):
    # - impl/scalar_quantizer/sq-avx512.cpp uses _mm256_loadu_epi8, which
    #   requires GCC 11+. Without it, drop the AVX512, AVX512_VPOPCNT, and
    #   AVX512_SPR dispatch levels and their sources so dispatch falls back to
    #   AVX2.
    # - impl/scalar_quantizer/sq-avx512-spr.cpp is compiled with the Sapphire
    #   Rapids flag set, including -mavx512fp16, which requires GCC 12+
    #   (Ubuntu 22.04 ships GCC 11). Without that flag, drop only the SPR
    #   dispatch level and its sources, falling back to AVX512_VPOPCNT.
    # Since faiss v1.16 (#5793), per-level SIMD .cpp files no longer carry
    # whole-file #ifdef COMPILE_SIMD_* guards, so disabled sources must be
    # removed from the faiss target's SOURCES property.
    # MSVC needs no handling (/arch:AVX512 has no per-feature flags and its
    # headers provide the intrinsics).
    if(IS_X86 AND NOT WIN32 AND TARGET faiss AND FAISS_OPT_LEVEL STREQUAL "dd")
        include(CheckCXXCompilerFlag)
        include(CheckCXXSourceCompiles)
        check_cxx_compiler_flag(
            "-mavx512fp16" COLMAP_COMPILER_SUPPORTS_AVX512FP16)
        set(CMAKE_REQUIRED_FLAGS
            "-mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw")
        check_cxx_source_compiles(
            "#include <immintrin.h>
             int main() {
                 const unsigned char* ptr = 0;
                 __m256i v = _mm256_loadu_epi8(ptr);
                 (void)v;
                 return 0;
             }"
            COLMAP_COMPILER_SUPPORTS_AVX512_LOADU_EPI8)
        unset(CMAKE_REQUIRED_FLAGS)

        set(_faiss_disabled_simd_levels "")
        set(_faiss_disabled_simd_srcs "")
        get_directory_property(
            _faiss_avx512_src
            DIRECTORY "${faiss_SOURCE_DIR}/faiss"
            DEFINITION FAISS_SIMD_AVX512_SRC)
        get_directory_property(
            _faiss_avx512_vpopcnt_src
            DIRECTORY "${faiss_SOURCE_DIR}/faiss"
            DEFINITION FAISS_SIMD_AVX512_VPOPCNT_SRC)
        get_directory_property(
            _faiss_avx512_spr_src
            DIRECTORY "${faiss_SOURCE_DIR}/faiss"
            DEFINITION FAISS_SIMD_AVX512_SPR_SRC)

        if(NOT COLMAP_COMPILER_SUPPORTS_AVX512_LOADU_EPI8)
            message(
                STATUS
                "Compiler lacks _mm256_loadu_epi8, disabling faiss AVX512 dispatch"
            )
            list(
                APPEND
                _faiss_disabled_simd_levels
                COMPILE_SIMD_AVX512
                COMPILE_SIMD_AVX512_VPOPCNT
                COMPILE_SIMD_AVX512_SPR)
            list(
                APPEND
                _faiss_disabled_simd_srcs
                ${_faiss_avx512_src}
                ${_faiss_avx512_vpopcnt_src}
                ${_faiss_avx512_spr_src})
        elseif(NOT COLMAP_COMPILER_SUPPORTS_AVX512FP16)
            message(
                STATUS
                "Compiler lacks -mavx512fp16, disabling faiss AVX512_SPR dispatch"
            )
            list(APPEND _faiss_disabled_simd_levels COMPILE_SIMD_AVX512_SPR)
            list(APPEND _faiss_disabled_simd_srcs ${_faiss_avx512_spr_src})
        endif()

        if(_faiss_disabled_simd_levels)
            get_target_property(_faiss_defs faiss COMPILE_DEFINITIONS)
            if(_faiss_defs)
                list(REMOVE_ITEM _faiss_defs ${_faiss_disabled_simd_levels})
                set_target_properties(
                    faiss PROPERTIES COMPILE_DEFINITIONS "${_faiss_defs}")
            endif()
        endif()

        if(_faiss_disabled_simd_srcs)
            get_target_property(_faiss_sources faiss SOURCES)
            if(_faiss_sources)
                foreach(_src IN LISTS _faiss_disabled_simd_srcs)
                    list(REMOVE_ITEM _faiss_sources
                         "${_src}"
                         "${faiss_SOURCE_DIR}/faiss/${_src}")
                endforeach()
                set_target_properties(
                    faiss PROPERTIES SOURCES "${_faiss_sources}")
            endif()
        endif()
        unset(_faiss_avx512_src)
        unset(_faiss_avx512_vpopcnt_src)
        unset(_faiss_avx512_spr_src)
        unset(_faiss_disabled_simd_levels)
        unset(_faiss_disabled_simd_srcs)
        unset(_faiss_defs)
        unset(_faiss_sources)
    endif()
    # Fix MSVC linker warning LNK4286: faiss headers use FAISS_API which
    # defaults to dllimport on Windows, but we build faiss as a static library.
    # Adding FAISS_MAIN_LIB as PUBLIC ensures consumers also get this defined.
    if(WIN32 AND TARGET faiss)
        target_compile_definitions(faiss PUBLIC FAISS_MAIN_LIB)
    endif()
    message(STATUS "Configuring faiss... done")
endif()

if(CASPAR_ENABLED AND NOT CUDA_ENABLED)
    message(FATAL_ERROR "Caspar requires CUDA")
endif()

if(CASPAR_ENABLED AND CUDA_ENABLED)

    # TODO(tordnat): Make Caspar set CASPAR_MIN_ARCH when generating build files
    set(CASPAR_MIN_ARCH 75)
    foreach(_arch ${CMAKE_CUDA_ARCHITECTURES})
        if(_arch LESS ${CASPAR_MIN_ARCH})
            message(FATAL_ERROR "Caspar requires CUDA architecture >= ${CASPAR_MIN_ARCH}, but ${_arch} was requested. "
                "Set CMAKE_CUDA_ARCHITECTURES to ${CASPAR_MIN_ARCH} or higher, or disable Caspar with -DCASPAR_ENABLED=OFF.")
        endif()
    endforeach()

    message(STATUS "Enabling Caspar support")

    if(CASPAR_USE_DOUBLE)
        set(_caspar_precision "f64")
    else()
        set(_caspar_precision "f32")
    endif()

    set(CASPAR_GEN_DIR
        "${CMAKE_SOURCE_DIR}/src/thirdparty/Symforce-Caspar/generated/${_caspar_precision}")

    if(NOT EXISTS "${CASPAR_GEN_DIR}/CMakeLists.txt")
        message(FATAL_ERROR
            "Caspar: pre-generated code not found for precision '${_caspar_precision}'.\n"
            "Expected: ${CASPAR_GEN_DIR}/CMakeLists.txt\n"
            "Re-run generate_caspar.py to regenerate.")
    endif()

    include(FetchContent)
    FetchContent_Declare(caspar
        SOURCE_DIR ${CASPAR_GEN_DIR}
        ${_fetch_content_declare_args}
    )
    message(STATUS "Configuring Caspar...")
    FetchContent_MakeAvailable(caspar)
    # Wrap the source-tree include path in BUILD_INTERFACE so caspar_lib_core
    # can be part of install(EXPORT). Caspar's generated CMakeLists.txt uses a
    # raw ${CMAKE_CURRENT_SOURCE_DIR} which CMake rejects on exported targets.
    set_target_properties(caspar_lib_core PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "$<BUILD_INTERFACE:${CASPAR_GEN_DIR}>")
    # Silence warnings from auto-generated Caspar CUDA sources, matching the
    # blanket `-w`/`/W0` policy applied to other thirdparty C++ code above.
    target_compile_options(caspar_lib_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-w>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=550>
        $<$<COMPILE_LANGUAGE:CXX>:$<IF:$<CXX_COMPILER_ID:MSVC>,/W0,-w>>
    )
    if(IS_MSVC)
        set(_MSVC_COMPACT_HEADER "${CASPAR_GEN_DIR}/../../msvc_compact.h")
        set(_MSVC_CUDA_COMPACT_HEADER "${CASPAR_GEN_DIR}/../../msvc_cuda_compact.h")
        target_compile_options(caspar_lib_core PRIVATE
            $<$<OR:$<COMPILE_LANGUAGE:C>,$<COMPILE_LANGUAGE:CXX>>:/FI${_MSVC_COMPACT_HEADER}>
            # Keep CUDA pre-includes minimal and use NVCC's native pre-include
            # option to avoid forcing C++ standard library headers into NVCC's
            # MSVC host pass.
            $<$<COMPILE_LANGUAGE:CUDA>:--pre-include="${_MSVC_CUDA_COMPACT_HEADER}">
        )
    endif()
    message(STATUS "Configuring Caspar... done")

    message(STATUS "Caspar precision:  ${_caspar_precision}")
    message(STATUS "Caspar source dir: ${CASPAR_GEN_DIR}")
endif()

if(CUNLS_ENABLED AND FETCH_CUNLS)
    include(FetchContent)
    set(_cunls_fetch_args "")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.28")
        set(_cunls_fetch_args "SYSTEM")
    endif()
    FetchContent_Declare(cunls
        URL https://github.com/nvidia-isaac/cuNLS/archive/43bb3322832896be9223388e3232f91c69658ec0.tar.gz
        URL_HASH SHA256=871a36c6d64785ec1bc513a74017db5b8aeab7b3f3ae99327d8db1ab396ea97c
        PATCH_COMMAND ${CMAKE_COMMAND}
            -DCUNLS_SOURCE_DIR=.
            -P "${CMAKE_CURRENT_SOURCE_DIR}/patch_cunls.cmake"
        ${_cunls_fetch_args}
    )
    message(STATUS "Configuring cuNLS...")
    set(_cunls_prev_build_shared "${BUILD_SHARED_LIBS}")
    set(_cunls_prev_build_testing "${BUILD_TESTING}")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(CUNLS_ENABLE_CUDSS OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(cunls)
    set(BUILD_SHARED_LIBS "${_cunls_prev_build_shared}" CACHE BOOL "" FORCE)
    set(BUILD_TESTING "${_cunls_prev_build_testing}" CACHE BOOL "" FORCE)
    # Silence warnings from fetched cuNLS CUDA/C++ targets under COLMAP's WERROR.
    foreach(_cunls_obj
        cunls_common cunls_factor cunls_linear_solver cunls_math
        cunls_minimizer cunls_state cunls_robustifier)
        if(TARGET ${_cunls_obj})
            if(IS_MSVC)
                target_compile_options(${_cunls_obj} PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/W0>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W0>)
            else()
                target_compile_options(${_cunls_obj} PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-w>
                    $<$<COMPILE_LANGUAGE:CUDA>:-w>)
            endif()
        endif()
    endforeach()
    message(STATUS "Configuring cuNLS... done")
endif()

set(CLANG_TIDY_EXE ${CLANG_TIDY_EXE_TEMP})
