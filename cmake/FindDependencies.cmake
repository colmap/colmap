# SPDX-License-Identifier: BSD-3-Clause

if(COLMAP_FIND_QUIETLY)
    set(COLMAP_FIND_TYPE QUIET)
else()
    set(COLMAP_FIND_TYPE REQUIRED)
endif()

# Track all the compile definitions
set(COLMAP_COMPILE_DEFINITIONS)
if(LSD_ENABLED)
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_LSD_ENABLED)
    message(STATUS "Enabling LSD support")
else()
    message(STATUS "Disabling LSD support")
endif()

find_package(OpenMP REQUIRED COMPONENTS C CXX)

# The scene/SfM containers in src/colmap/util/hash_containers.h are
# boost::unordered flat/node maps. They are data members of classes in public
# headers, so their layout is part of COLMAP's ABI and must not depend on the
# build machine. boost::unordered_node_map requires Boost >= 1.84, which is
# newer than the apt Boost on Ubuntu 24.04 (1.83) and earlier.
#
# Where the system Boost is too old, build a pinned Boost from source rather
# than vendoring boost-unordered alone. A partial copy has to be placed ahead of
# the system Boost on the include path to win, which also shadows the support
# modules it brings with it (core, config, mp11, ...). The rest of the system
# Boost then compiles against those newer headers -- including Boost.Graph and
# Boost.ProgramOptions, whose compiled libraries were built against the older
# ones. Taking all of Boost from one place keeps headers and libraries
# consistent.
set(COLMAP_MIN_BOOST_VERSION "1.84.0")

# find_package(colmap) pre-sets this to what COLMAP was built with, so consumers
# follow the installed binaries instead of re-deciding from their own Boost.
if(NOT DEFINED COLMAP_BOOST_FROM_SYSTEM)
    # The version requirement has to go into the find_package() call rather than
    # be checked afterwards: a successful find defines the Boost:: imported
    # targets, and those collide with the ALIAS targets the pinned Boost creates
    # below. Requesting the minimum version makes a too-old Boost fail the
    # version check before any target is defined. No COMPONENTS either: a
    # missing component leaves Boost_FOUND false but still defines the header
    # targets, so the probe only asks the version question and lets the real
    # find_package() below report a missing graph or program_options.
    find_package(Boost ${COLMAP_MIN_BOOST_VERSION} QUIET)
    if(Boost_FOUND)
        set(COLMAP_BOOST_FROM_SYSTEM TRUE)
    else()
        set(COLMAP_BOOST_FROM_SYSTEM FALSE)
    endif()
endif()

# The header-only Boost libraries COLMAP includes directly. A system Boost has
# one include directory that Boost::headers already covers, but the CMake-native
# Boost build keeps every library in its own directory and its own target, so
# there they have to be named one by one. COLMAP_BOOST_HEADER_LIBS below is what
# the targets link against.
set(COLMAP_BOOST_HEADER_COMPONENTS
    algorithm
    container_hash
    heap
    preprocessor
    property_map
    property_tree
    unordered
    utility)

if(COLMAP_BOOST_FROM_SYSTEM)
    find_package(Boost ${COLMAP_FIND_TYPE} COMPONENTS
                 graph
                 program_options
                 OPTIONAL_COMPONENTS
                 system)
    set(COLMAP_BOOST_HEADER_LIBS Boost::headers)
    if("${Boost_VERSION_STRING}" VERSION_LESS "${COLMAP_MIN_BOOST_VERSION}")
        message(FATAL_ERROR
                "COLMAP requires Boost >= ${COLMAP_MIN_BOOST_VERSION} for "
                "boost::unordered_node_map, but found Boost "
                "${Boost_VERSION_STRING}. Upgrade Boost or configure with "
                "-DFETCH_BOOST=ON to build a pinned copy from source.")
    endif()
    message(STATUS "Using system Boost ${Boost_VERSION_STRING}")
elseif(COLMAP_BOOST_VENDORED_CONFIG_DIR)
    # Consumer path: the installed COLMAP shipped its own Boost, so use that one
    # rather than fetching and building a second copy.
    find_package(Boost ${COLMAP_FIND_TYPE} CONFIG
                 PATHS "${COLMAP_BOOST_VENDORED_CONFIG_DIR}" NO_DEFAULT_PATH
                 COMPONENTS graph program_options
                            ${COLMAP_BOOST_HEADER_COMPONENTS})
    set(COLMAP_BOOST_HEADER_LIBS Boost::headers)
    foreach(_component IN LISTS COLMAP_BOOST_HEADER_COMPONENTS)
        list(APPEND COLMAP_BOOST_HEADER_LIBS Boost::${_component})
    endforeach()
    message(STATUS
            "Using Boost vendored by COLMAP at ${COLMAP_BOOST_VENDORED_CONFIG_DIR}")
elseif(FETCH_BOOST)
    # Fallback only, reached when the probe above found no system Boost of the
    # required version. FETCH_BOOST being ON does not by itself download Boost.
    include(FetchContent)
    set(COLMAP_FETCH_BOOST_VERSION "1.92.0")
    # Only the libraries COLMAP uses, plus their dependencies, are configured;
    # the rest of the archive is left alone. Building graph and program_options
    # from source is a few seconds of the total build.
    set(BOOST_INCLUDE_LIBRARIES
        graph
        program_options
        ${COLMAP_BOOST_HEADER_COMPONENTS})
    set(COLMAP_BOOST_HEADER_LIBS Boost::headers)
    foreach(_component IN LISTS COLMAP_BOOST_HEADER_COMPONENTS)
        list(APPEND COLMAP_BOOST_HEADER_LIBS Boost::${_component})
    endforeach()
    set(BOOST_ENABLE_MPI OFF)
    set(BOOST_ENABLE_PYTHON OFF)
    set(BOOST_INSTALL_LAYOUT system)
    # As a subproject Boost skips its install rules by default, which would both
    # leave the headers out of COLMAP's install tree and keep its targets out of
    # any export set, breaking COLMAP's own install(EXPORT).
    set(BOOST_SKIP_INSTALL_RULES OFF)
    # Install Boost into a COLMAP-private subdirectory rather than the prefix
    # root. Installing with the default prefix would otherwise drop Boost 1.92
    # into /usr/local/include/boost, which precedes /usr/include on the default
    # search path and would shadow the system Boost for everything else built on
    # that machine. Boost keys all of its install rules off the three variables
    # below, so point them at the private directory for the subproject and
    # restore COLMAP's own values afterwards.
    set(COLMAP_BOOST_INSTALL_SUBDIR "colmap/thirdparty/boost")
    set(_colmap_install_includedir "${CMAKE_INSTALL_INCLUDEDIR}")
    set(_colmap_install_libdir "${CMAKE_INSTALL_LIBDIR}")
    set(CMAKE_INSTALL_INCLUDEDIR
        "${_colmap_install_includedir}/${COLMAP_BOOST_INSTALL_SUBDIR}")
    set(CMAKE_INSTALL_LIBDIR
        "${_colmap_install_libdir}/${COLMAP_BOOST_INSTALL_SUBDIR}")
    set(BOOST_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake")
    # Record where the package config lands, so colmap-config.cmake can point
    # consumers at the same copy.
    set(COLMAP_BOOST_INSTALL_CMAKEDIR
        "${BOOST_INSTALL_CMAKEDIR}/Boost-${COLMAP_FETCH_BOOST_VERSION}")
    message(STATUS "Configuring Boost ${COLMAP_FETCH_BOOST_VERSION}...")
    FetchContent_Declare(Boost
        URL https://github.com/boostorg/boost/releases/download/boost-${COLMAP_FETCH_BOOST_VERSION}/boost-${COLMAP_FETCH_BOOST_VERSION}-cmake.tar.xz
        URL_HASH SHA256=9bed76128d4e46755dbe818487788c6fceb6f72b378f4daa49b7e1e600d9088d
        SYSTEM
    )
    FetchContent_MakeAvailable(Boost)
    set(CMAKE_INSTALL_INCLUDEDIR "${_colmap_install_includedir}")
    set(CMAKE_INSTALL_LIBDIR "${_colmap_install_libdir}")
    message(STATUS "Configuring Boost ${COLMAP_FETCH_BOOST_VERSION}... done")
else()
    message(FATAL_ERROR
            "No Boost >= ${COLMAP_MIN_BOOST_VERSION} was found and FETCH_BOOST "
            "is OFF, so boost::unordered_node_map is unavailable. Upgrade Boost "
            "or set -DFETCH_BOOST=ON.")
endif()

# Protobuf Edition 2024 requires protoc / runtime >= v32.0 (C++ runtime 6.32.0).
# Ubuntu 22.04/24.04 apt ships Protobuf 3.12/3.21 (without protobuf-config.cmake),
# whereas vcpkg and Homebrew ship Edition 2024-capable versions. Mirror the
# FETCH_BOOST strategy: prefer a sufficiently new system/vcpkg/Homebrew Protobuf,
# and otherwise build a pinned Protobuf + Abseil into a COLMAP-private prefix.
set(COLMAP_MIN_PROTOBUF_VERSION "32.0")

# Protobuf's protobuf-config-version.cmake reports 2-part release versions
# (e.g., "33.4" or "36.2"), while some packagers report 3-part C++ ABI versions
# (e.g., "6.33.4" or "7.36.2"). Normalize both to the release number ("33.4").
function(_colmap_normalize_protobuf_version raw_version out_var)
    string(REGEX MATCH "^([0-9]+)\\.([0-9]+)(\\.[0-9]+)?" _match "${raw_version}")
    if(_match)
        set(_first "${CMAKE_MATCH_1}")
        if(_first LESS 20 AND NOT "${CMAKE_MATCH_3}" STREQUAL "")
            set(${out_var} "${CMAKE_MATCH_2}${CMAKE_MATCH_3}" PARENT_SCOPE)
            return()
        endif()
    endif()
    set(${out_var} "${raw_version}" PARENT_SCOPE)
endfunction()

if(NOT DEFINED COLMAP_PROTOBUF_FROM_SYSTEM)
    # Probe installed CONFIG versions without loading protobuf-config.cmake or
    # defining imported protobuf::* targets (which would collide with the
    # FetchContent fallback below when system Protobuf is < 32.0). Passing an
    # impossible version populates protobuf_CONSIDERED_VERSIONS while always
    # rejecting before any target is created.
    set(_colmap_saved_protobuf_dir_defined FALSE)
    if(DEFINED protobuf_DIR)
        set(_colmap_saved_protobuf_dir_defined TRUE)
        set(_colmap_saved_protobuf_dir "${protobuf_DIR}")
    endif()
    find_package(protobuf 999.0 CONFIG QUIET)
    set(_colmap_pb_config_dir "")
    list(LENGTH protobuf_CONSIDERED_VERSIONS _colmap_num_pb_versions)
    list(LENGTH protobuf_CONSIDERED_CONFIGS _colmap_num_pb_configs)
    if(_colmap_num_pb_versions EQUAL _colmap_num_pb_configs AND _colmap_num_pb_versions GREATER 0)
        math(EXPR _colmap_pb_last_idx "${_colmap_num_pb_versions} - 1")
        foreach(_idx RANGE 0 ${_colmap_pb_last_idx})
            list(GET protobuf_CONSIDERED_VERSIONS ${_idx} _candidate_version)
            _colmap_normalize_protobuf_version("${_candidate_version}" _norm_version)
            if("${_norm_version}" VERSION_GREATER_EQUAL "${COLMAP_MIN_PROTOBUF_VERSION}")
                list(GET protobuf_CONSIDERED_CONFIGS ${_idx} _candidate_config)
                get_filename_component(_colmap_pb_config_dir "${_candidate_config}" DIRECTORY)
                break()
            endif()
        endforeach()
    endif()
    if(_colmap_saved_protobuf_dir_defined)
        set(protobuf_DIR "${_colmap_saved_protobuf_dir}" CACHE PATH "" FORCE)
    else()
        unset(protobuf_DIR CACHE)
    endif()

    set(COLMAP_PROTOBUF_FROM_SYSTEM FALSE)
    if(_colmap_pb_config_dir)
        find_package(protobuf CONFIG QUIET
                     PATHS "${_colmap_pb_config_dir}" NO_DEFAULT_PATH)
        if(protobuf_FOUND)
            if(NOT TARGET protobuf::libprotobuf OR NOT TARGET protobuf::protoc)
                message(FATAL_ERROR
                        "Found Protobuf ${protobuf_VERSION} at ${_colmap_pb_config_dir}, "
                        "but protobuf::libprotobuf or protobuf::protoc is missing. "
                        "Install the protoc compiler package or pass "
                        "-DCMAKE_DISABLE_FIND_PACKAGE_protobuf=ON -DFETCH_PROTOBUF=ON.")
            endif()
            set(COLMAP_PROTOBUF_FROM_SYSTEM TRUE)
        endif()
    endif()
endif()

if(COLMAP_PROTOBUF_FROM_SYSTEM)
    if(NOT TARGET protobuf::libprotobuf OR NOT DEFINED protobuf_VERSION)
        find_package(protobuf ${COLMAP_FIND_TYPE} CONFIG)
    endif()
    set(_colmap_raw_protobuf_version "${protobuf_VERSION}")
    if(NOT _colmap_raw_protobuf_version AND DEFINED Protobuf_VERSION)
        set(_colmap_raw_protobuf_version "${Protobuf_VERSION}")
    endif()
    _colmap_normalize_protobuf_version("${_colmap_raw_protobuf_version}" _colmap_protobuf_release_version)
    if("${_colmap_protobuf_release_version}" VERSION_LESS "${COLMAP_MIN_PROTOBUF_VERSION}")
        message(FATAL_ERROR
                "COLMAP requires Protobuf >= ${COLMAP_MIN_PROTOBUF_VERSION} "
                "(Edition 2024), but found Protobuf ${_colmap_raw_protobuf_version}.")
    endif()
    message(STATUS "Using system Protobuf ${_colmap_raw_protobuf_version}")
elseif(COLMAP_PROTOBUF_VENDORED_CMAKE_DIR)
    # Consumer path: resolve the exact vendored absl, utf8_range, and protobuf
    # installed alongside COLMAP rather than picking up system copies.
    find_package(absl ${COLMAP_FIND_TYPE} CONFIG
                 PATHS "${COLMAP_PROTOBUF_VENDORED_CMAKE_DIR}/absl" NO_DEFAULT_PATH)
    find_package(utf8_range ${COLMAP_FIND_TYPE} CONFIG
                 PATHS "${COLMAP_PROTOBUF_VENDORED_CMAKE_DIR}/utf8_range" NO_DEFAULT_PATH)
    find_package(protobuf ${COLMAP_FIND_TYPE} CONFIG
                 PATHS "${COLMAP_PROTOBUF_VENDORED_CMAKE_DIR}/protobuf" NO_DEFAULT_PATH)
    message(STATUS
            "Using Protobuf vendored by COLMAP at ${COLMAP_PROTOBUF_VENDORED_CMAKE_DIR}")
elseif(FETCH_PROTOBUF)
    include(FetchContent)
    set(COLMAP_FETCH_ABSL_VERSION "20250512.1")
    set(COLMAP_FETCH_PROTOBUF_VERSION "33.4")

    set(COLMAP_PROTOBUF_INSTALL_SUBDIR "colmap/thirdparty/protobuf")
    set(_colmap_pb_install_includedir "${CMAKE_INSTALL_INCLUDEDIR}")
    set(_colmap_pb_install_libdir "${CMAKE_INSTALL_LIBDIR}")
    set(_colmap_pb_install_bindir "${CMAKE_INSTALL_BINDIR}")
    set(_colmap_pb_had_build_testing FALSE)
    if(DEFINED BUILD_TESTING)
        set(_colmap_pb_had_build_testing TRUE)
        set(_colmap_pb_saved_build_testing "${BUILD_TESTING}")
    endif()
    set(_colmap_pb_had_build_shared FALSE)
    if(DEFINED BUILD_SHARED_LIBS)
        set(_colmap_pb_had_build_shared TRUE)
        set(_colmap_pb_saved_build_shared "${BUILD_SHARED_LIBS}")
    endif()
    set(_colmap_pb_had_install_cmakedir FALSE)
    if(DEFINED CACHE{CMAKE_INSTALL_CMAKEDIR})
        set(_colmap_pb_had_install_cmakedir TRUE)
        set(_colmap_pb_saved_install_cmakedir "$CACHE{CMAKE_INSTALL_CMAKEDIR}")
    endif()
    set(CMAKE_INSTALL_INCLUDEDIR
        "${_colmap_pb_install_includedir}/${COLMAP_PROTOBUF_INSTALL_SUBDIR}")
    set(CMAKE_INSTALL_LIBDIR
        "${_colmap_pb_install_libdir}/${COLMAP_PROTOBUF_INSTALL_SUBDIR}")
    # Keep vendored protoc out of bin/colmap (which collides with the colmap
    # executable itself) and out of top-level bin/ (so it never shadows system
    # protoc).
    set(CMAKE_INSTALL_BINDIR "${CMAKE_INSTALL_LIBDIR}/bin")
    set(COLMAP_PROTOBUF_INSTALL_CMAKE_ROOT "${CMAKE_INSTALL_LIBDIR}/cmake")
    set(CMAKE_INSTALL_CMAKEDIR
        "${COLMAP_PROTOBUF_INSTALL_CMAKE_ROOT}/protobuf"
        CACHE STRING "Protobuf CMake install dir" FORCE)

    # Always build vendored Abseil and Protobuf as static PIC libraries so they
    # link cleanly into both static and shared COLMAP builds without requiring
    # colmap/thirdparty/protobuf on the runtime RPATH.
    set(BUILD_SHARED_LIBS OFF)

    # Fetch Abseil first so Protobuf uses our pinned, privately-installed copy
    # instead of picking up an older incompatible system libabsl-dev.
    set(ABSL_PROPAGATE_CXX_STD ON CACHE BOOL "" FORCE)
    set(ABSL_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
    set(ABSL_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(BUILD_TESTING OFF)
    message(STATUS "Configuring Abseil ${COLMAP_FETCH_ABSL_VERSION} for Protobuf...")
    FetchContent_Declare(absl
        URL https://github.com/abseil/abseil-cpp/releases/download/${COLMAP_FETCH_ABSL_VERSION}/abseil-cpp-${COLMAP_FETCH_ABSL_VERSION}.tar.gz
        URL_HASH SHA256=9b7a064305e9fd94d124ffa6cc358592eb42b5da588fb4e07d09254aa40086db
        SYSTEM
    )
    FetchContent_MakeAvailable(absl)

    set(protobuf_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(protobuf_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(protobuf_BUILD_PROTOC_BINARIES ON CACHE BOOL "" FORCE)
    set(protobuf_MSVC_STATIC_RUNTIME OFF CACHE BOOL "" FORCE)
    set(protobuf_WITH_ZLIB OFF CACHE BOOL "" FORCE)
    set(protobuf_INSTALL ON CACHE BOOL "" FORCE)
    set(protobuf_INSTALL_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(protobuf_FORCE_FETCH_DEPENDENCIES OFF CACHE BOOL "" FORCE)
    message(STATUS "Configuring Protobuf ${COLMAP_FETCH_PROTOBUF_VERSION}...")
    FetchContent_Declare(protobuf
        URL https://github.com/protocolbuffers/protobuf/releases/download/v${COLMAP_FETCH_PROTOBUF_VERSION}/protobuf-${COLMAP_FETCH_PROTOBUF_VERSION}.tar.gz
        URL_HASH SHA256=bc670a4e34992c175137ddda24e76562bb928f849d712a0e3c2fb2e19249bea1
        SYSTEM
    )
    FetchContent_MakeAvailable(protobuf)

    set(CMAKE_INSTALL_INCLUDEDIR "${_colmap_pb_install_includedir}")
    set(CMAKE_INSTALL_LIBDIR "${_colmap_pb_install_libdir}")
    set(CMAKE_INSTALL_BINDIR "${_colmap_pb_install_bindir}")
    if(_colmap_pb_had_build_testing)
        set(BUILD_TESTING "${_colmap_pb_saved_build_testing}")
    else()
        unset(BUILD_TESTING)
    endif()
    if(_colmap_pb_had_build_shared)
        set(BUILD_SHARED_LIBS "${_colmap_pb_saved_build_shared}")
    else()
        unset(BUILD_SHARED_LIBS)
    endif()
    if(_colmap_pb_had_install_cmakedir)
        set(CMAKE_INSTALL_CMAKEDIR "${_colmap_pb_saved_install_cmakedir}" CACHE STRING "" FORCE)
    else()
        unset(CMAKE_INSTALL_CMAKEDIR CACHE)
    endif()
    message(STATUS "Configuring Protobuf ${COLMAP_FETCH_PROTOBUF_VERSION}... done")
else()
    message(FATAL_ERROR
            "No Protobuf >= ${COLMAP_MIN_PROTOBUF_VERSION} (Edition 2024) was "
            "found and FETCH_PROTOBUF is OFF. Upgrade Protobuf or set "
            "-DFETCH_PROTOBUF=ON.")
endif()

find_package(Eigen3 ${COLMAP_FIND_TYPE})

find_package(OpenImageIO ${COLMAP_FIND_TYPE})

find_package(Metis ${COLMAP_FIND_TYPE})

find_package(SQLite3 ${COLMAP_FIND_TYPE})
# Older CMake versions define SQLite::SQLite3 instead of SQLite3::SQLite3.
if(NOT TARGET SQLite3::SQLite3 AND TARGET SQLite::SQLite3)
    add_library(SQLite3::SQLite3 ALIAS SQLite::SQLite3)
endif()

set(OpenGL_GL_PREFERENCE GLVND)
find_package(OpenGL ${COLMAP_FIND_TYPE})

find_package(Glew ${COLMAP_FIND_TYPE})

find_package(Git)

find_package(CHOLMOD REQUIRED)

# Ceres and glog expose gflags::gflags in their interface dependencies, but gflags
# only defines the namespaced target when GFLAGS_USE_TARGET_NAMESPACE is ON. Bridge
# the gap so consumers can resolve the expected target when only the plain target exists.
find_package(gflags CONFIG QUIET)
if(NOT TARGET gflags::gflags AND TARGET gflags)
    add_library(gflags::gflags ALIAS gflags)
endif()

# Ceres is found before Glog on purpose. Some distributions (e.g. Fedora) ship a
# Ceres whose bundled FindGlog.cmake unconditionally calls add_library(glog::glog)
# in module mode. If we created the glog::glog target first, that call collides
# with a "target already exists" error (see issue #3347). By finding Ceres first,
# Ceres creates glog::glog itself, and our subsequent find_package(Glog) reuses
# the existing target instead.
find_package(Ceres ${COLMAP_FIND_TYPE})
if(NOT TARGET Ceres::ceres)
    # Older Ceres versions don't come with an imported interface target.
    add_library(Ceres::ceres INTERFACE IMPORTED)
    target_include_directories(
        Ceres::ceres INTERFACE ${CERES_INCLUDE_DIRS})
    target_link_libraries(
        Ceres::ceres INTERFACE ${CERES_LIBRARIES})
endif()

find_package(Glog ${COLMAP_FIND_TYPE})
if(DEFINED glog_VERSION_MAJOR)
  # Older versions of glog don't export version variables.
  list(APPEND COLMAP_COMPILE_DEFINITIONS GLOG_VERSION_MAJOR=${glog_VERSION_MAJOR})
  list(APPEND COLMAP_COMPILE_DEFINITIONS GLOG_VERSION_MINOR=${glog_VERSION_MINOR})
endif()

if(TESTS_ENABLED)
    find_package(GTest ${COLMAP_FIND_TYPE})
endif()

if(HIP_ENABLED)
    # Locate the ROCm installation. Precedence: an explicit -DROCM_PATH, then the
    # ROCM_PATH environment variable, then a pip/venv ROCm install (AMD's TheRock
    # packaging exposes a "rocm-sdk" helper that reports its own root), then the
    # system default /opt/rocm. This lets a non-default install (e.g. a Python
    # virtualenv) be picked up without hand-setting paths.
    find_program(ROCM_SDK_EXECUTABLE rocm-sdk)
    set(_rocm_path_default "/opt/rocm")
    if(DEFINED ENV{ROCM_PATH})
        set(_rocm_path_default "$ENV{ROCM_PATH}")
    elseif(ROCM_SDK_EXECUTABLE)
        execute_process(
            COMMAND "${ROCM_SDK_EXECUTABLE}" path --root
            OUTPUT_VARIABLE _rocm_sdk_root
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
            RESULT_VARIABLE _rocm_sdk_root_result)
        if(_rocm_sdk_root_result EQUAL 0 AND IS_DIRECTORY "${_rocm_sdk_root}")
            set(_rocm_path_default "${_rocm_sdk_root}")
        endif()
    endif()
    set(ROCM_PATH "${_rocm_path_default}" CACHE PATH "Path to ROCm installation")
    list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
    find_package(hip REQUIRED)
    find_package(hiprand REQUIRED)
    find_package(rocrand REQUIRED)
    # enable_language(HIP) introduces a separate CMake HIP language with its
    # own flag namespace (CMAKE_HIP_FLAGS / CMAKE_HIP_ARCHITECTURES). Only
    # files marked with set_source_files_properties(... LANGUAGE HIP) are
    # compiled by the HIP toolchain; ordinary C++ files keep using the host
    # compiler. This is the same pattern PyTorch uses to compile a small
    # number of HIP translation units inside an otherwise plain C++ build.
    enable_language(HIP)
    if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
        # When the user does not pin the target architectures, try to discover
        # them from the local ROCm install via "rocm-sdk targets" (TheRock); it
        # prints the gfx IDs the SDK was built for as a Python-style list, e.g.
        # ['gfx1100', 'gfx1101']. Extract the gfx tokens regardless of quoting or
        # separators, and fall back to a portable default set of validated parts.
        set(_hip_archs "")
        if(ROCM_SDK_EXECUTABLE)
            execute_process(
                COMMAND "${ROCM_SDK_EXECUTABLE}" targets
                OUTPUT_VARIABLE _rocm_sdk_targets
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
                RESULT_VARIABLE _rocm_sdk_targets_result)
            if(_rocm_sdk_targets_result EQUAL 0)
                string(REGEX MATCHALL "gfx[0-9a-fA-F]+" _hip_archs "${_rocm_sdk_targets}")
            endif()
        endif()
        if(NOT _hip_archs)
            set(_hip_archs "gfx90a;gfx942;gfx1100")
        endif()
        set(CMAKE_HIP_ARCHITECTURES "${_hip_archs}" CACHE STRING
            "AMD GPU architectures to compile HIP code for" FORCE)
    endif()
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_HIP_ENABLED)
endif()

if(CGAL_ENABLED)
    set(CGAL_DO_NOT_WARN_ABOUT_CMAKE_BUILD_TYPE TRUE)
    # We do not use CGAL data. This prevents an unnecessary warning by CMake.
    set(CGAL_DATA_DIR "unused")
    find_package(CGAL ${COLMAP_FIND_TYPE})
endif()

if(CGAL_FOUND)
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_CGAL_ENABLED)
    list(APPEND CGAL_LIBRARY ${CGAL_LIBRARIES})
    message(STATUS "Found CGAL")
    message(STATUS "  Includes : ${CGAL_INCLUDE_DIRS}")
    message(STATUS "  Libraries : ${CGAL_LIBRARY}")
    if(NOT TARGET CGAL)
        # Older CGAL versions don't come with an imported interface target.
        add_library(CGAL INTERFACE IMPORTED)
        target_include_directories(
            CGAL INTERFACE ${CGAL_INCLUDE_DIRS} ${GMP_INCLUDE_DIR})
        target_link_libraries(
            CGAL INTERFACE ${CGAL_LIBRARY} ${GMP_LIBRARIES})
    endif()
    list(APPEND COLMAP_LINK_DIRS ${CGAL_LIBRARIES_DIR})
else()
    if(CGAL_ENABLED)
        set(CGAL_ENABLED OFF)
        message(STATUS "Disabling CGAL support (not found)")
    else()
        message(STATUS "Disabling CGAL support")
    endif()
endif()

if(DOWNLOAD_ENABLED)
    # The OpenSSL package in vcpkg seems broken under Windows and leads to
    # missing certificate verification when connecting to SSL servers. We
    # therefore use curl[sspi] (i.e., native Windows SSL/TLS) under Windows
    # and curl[openssl] otherwise.
    find_package(CURL QUIET)
    set(CRYPTO_FOUND FALSE)
    if(IS_MSVC AND IS_ARM64)
        # OpenSSL crashes for ARM64 under Windows. We therefore fall back to
        # CryptoPP as an alternative to OpenSSL for SHA256 computation.
        find_package(CryptoPP QUIET)
        if(CryptoPP_FOUND)
            set(CRYPTO_FOUND TRUE)
        else()
            message(STATUS "CryptoPP not found")
        endif()
    else()
        find_package(OpenSSL QUIET COMPONENTS Crypto)
        if(OpenSSL_FOUND)
            set(CRYPTO_FOUND TRUE)
        else()
            message(STATUS "OpenSSL::Crypto not found")
        endif()
    endif()
    if(CURL_FOUND AND CRYPTO_FOUND)
        message(STATUS "Enabling download support")
        list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_DOWNLOAD_ENABLED)
    else()
        set(DOWNLOAD_ENABLED OFF)
        message(STATUS "Disabling download support (Curl/Crypto not found)")
    endif()
else()
    message(STATUS "Disabling download support")
endif()

if(NOT FETCH_POSELIB)
    find_package(PoseLib ${COLMAP_FIND_TYPE})
endif()

if(NOT FETCH_FAISS)
    find_package(faiss ${COLMAP_FIND_TYPE})
endif()

set(COLMAP_LINK_DIRS ${Boost_LIBRARY_DIRS})

set(CUDA_MIN_VERSION "7.0")
if(CUDA_ENABLED)
    if(CMAKE_VERSION VERSION_LESS 3.17)
        find_package(CUDA QUIET)
        if(CUDA_FOUND)
            message(STATUS "Found CUDA version ${CUDA_VERSION} installed in "
                    "${CUDA_TOOLKIT_ROOT_DIR} via legacy CMake (<3.17) module. "
                    "Using the legacy CMake module means that any installation of "
                    "COLMAP will require that the CUDA libraries are "
                    "available under LD_LIBRARY_PATH.")
            message(STATUS "Found CUDA ")
            message(STATUS "  Includes : ${CUDA_INCLUDE_DIRS}")
            message(STATUS "  Libraries : ${CUDA_LIBRARIES}")

            enable_language(CUDA)

            macro(declare_imported_cuda_target module)
                add_library(CUDA::${module} INTERFACE IMPORTED)
                target_include_directories(
                    CUDA::${module} INTERFACE ${CUDA_INCLUDE_DIRS})
                target_link_libraries(
                    CUDA::${module} INTERFACE ${CUDA_${module}_LIBRARY} ${ARGN})
            endmacro()

            declare_imported_cuda_target(cudart ${CUDA_LIBRARIES})
            declare_imported_cuda_target(curand ${CUDA_LIBRARIES})

            set(CUDAToolkit_VERSION "${CUDA_VERSION_STRING}")
            set(CUDAToolkit_BIN_DIR "${CUDA_TOOLKIT_ROOT_DIR}/bin")
        else()
            message(STATUS "Disabling CUDA support (not found)")
        endif()
    else()
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(CUDA_FOUND ON)
            enable_language(CUDA)
        else()
            message(STATUS "Disabling CUDA support (not found)")
        endif()
    endif()
else()
    message(STATUS "Disabling CUDA support")
endif()

if(CUDA_ENABLED AND CUDA_FOUND)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "native")
    endif()

    # Caspar's Symforce-generated kernels use cooperative_groups::labeled_partition
    # and atomicAdd_block, which require compute capability >= 7.0. Fail early with
    # a clear message instead of a cryptic nvcc error deep in the kernel build. The
    # numeric check handles list entries and -real/-virtual suffixes; the special
    # values native/all/all-major cannot be resolved statically here, so they only
    # get a warning (nvcc may fall back to an older default arch in build
    # environments without a visible GPU >= 7.0, e.g. containerized builds).
    if(CASPAR_ENABLED)
        foreach(_caspar_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
            string(REGEX MATCH "^([0-9]+)" _caspar_arch_num "${_caspar_arch}")
            if(_caspar_arch_num AND _caspar_arch_num LESS 70)
                message(FATAL_ERROR
                    "CASPAR_ENABLED requires CUDA architecture >= 70 (compute "
                    "capability 7.0), but CMAKE_CUDA_ARCHITECTURES contains "
                    "'${_caspar_arch}'. Set -DCMAKE_CUDA_ARCHITECTURES to 70+.")
            endif()
        endforeach()
        if(CMAKE_CUDA_ARCHITECTURES MATCHES "native|all|all-major")
            message(WARNING
                "CASPAR_ENABLED with CMAKE_CUDA_ARCHITECTURES='${CMAKE_CUDA_ARCHITECTURES}': "
                "Caspar requires compute capability >= 7.0, which cannot be "
                "verified statically for this value. In an environment without a "
                "visible GPU >= 7.0 (e.g. containerized builds) nvcc may fall back "
                "to an older default arch and fail with cryptic kernel errors. "
                "Set -DCMAKE_CUDA_ARCHITECTURES explicitly (e.g. 75, 86).")
        endif()
    endif()

    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_CUDA_ENABLED)

    # Do not show warnings if the architectures are deprecated.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")
    # Suppress warnings related to Eigen:
    # Calling a constexpr __host__ function from a __host__ __device__ function is not allowed.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    # Explicitly set PIC flags for CUDA targets.
    if(NOT IS_MSVC)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --compiler-options -fPIC")
    endif()

    # Handle MSVC runtime library for CUDA to support static CRT linking.
    # CMake's default CUDA flags use /MD (dynamic), but if the user is building
    # with static CRT (/MT), we need to override the CUDA flags to match.
    if(IS_MSVC)
        # Detect the runtime library from CMAKE_MSVC_RUNTIME_LIBRARY or CXX flags
        set(_COLMAP_USE_STATIC_RUNTIME OFF)

        if(DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
            if(CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "MultiThreaded" AND
               NOT CMAKE_MSVC_RUNTIME_LIBRARY MATCHES "DLL")
                set(_COLMAP_USE_STATIC_RUNTIME ON)
            endif()
        elseif(CMAKE_CXX_FLAGS_DEBUG MATCHES "/MTd" OR
               CMAKE_CXX_FLAGS_RELEASE MATCHES "/MT[^d]" OR
               CMAKE_CXX_FLAGS MATCHES "/MT")
            set(_COLMAP_USE_STATIC_RUNTIME ON)
        endif()

        if(_COLMAP_USE_STATIC_RUNTIME)
            message(STATUS "CUDA: Using static MSVC runtime library (/MT)")
            # Replace /MD with /MT in CUDA flags for each build type
            foreach(_BUILD_TYPE DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
                if(DEFINED CMAKE_CUDA_FLAGS_${_BUILD_TYPE})
                    string(REPLACE "-MDd" "-MTd" CMAKE_CUDA_FLAGS_${_BUILD_TYPE}
                           "${CMAKE_CUDA_FLAGS_${_BUILD_TYPE}}")
                    string(REPLACE "-MD" "-MT" CMAKE_CUDA_FLAGS_${_BUILD_TYPE}
                           "${CMAKE_CUDA_FLAGS_${_BUILD_TYPE}}")
                    string(REPLACE "/MDd" "/MTd" CMAKE_CUDA_FLAGS_${_BUILD_TYPE}
                           "${CMAKE_CUDA_FLAGS_${_BUILD_TYPE}}")
                    string(REPLACE "/MD" "/MT" CMAKE_CUDA_FLAGS_${_BUILD_TYPE}
                           "${CMAKE_CUDA_FLAGS_${_BUILD_TYPE}}")
                endif()
            endforeach()
        endif()

        unset(_COLMAP_USE_STATIC_RUNTIME)
    endif()

    message(STATUS "Enabling CUDA support (version: ${CUDAToolkit_VERSION}, "
                    "archs: ${CMAKE_CUDA_ARCHITECTURES})")
else()
    set(CUDA_ENABLED OFF)
endif()

if(ONNX_ENABLED)
    if(FETCH_ONNX)
        include(FetchContent)

        message(STATUS "Configuring onnxruntime...")

        set(ONNX_VERSION "1.32.0")
        # Upstream ONNX Runtime release archives are no longer available on GitHub, so
        # COLMAP mirrors them in its own GitHub release. The archives are repackaged
        # from Microsoft's official NuGet packages (see the release notes for details),
        # following the layout of the former upstream release archives.
        set(_onnx_base_url
            "https://github.com/colmap/colmap/releases/download/deps-onnxruntime-v${ONNX_VERSION}")
        # ONNX Runtime ships separate GPU binaries per CUDA major version
        # (gpu_cuda12 / gpu_cuda13). We consume the CUDA 12 build below, so CUDA
        # >= 12 is required for the GPU execution provider.
        if(CUDA_ENABLED AND CUDA_FOUND AND CUDAToolkit_VERSION VERSION_LESS "12.0")
            message(WARNING
                "ONNX Runtime ${ONNX_VERSION} GPU binary is built with CUDA >= 12, "
                "but CUDA ${CUDAToolkit_VERSION} was detected. The ONNX Runtime CUDA "
                "execution provider may fail at runtime, CPU execution will continue to work. "
                "Consider upgrading CUDA to >= 12 or using a source-built onnxruntime.")
        endif()

        if(IS_MACOS)
            if(CMAKE_OSX_ARCHITECTURES)
                set(_COLMAP_MACOS_ARCH ${CMAKE_OSX_ARCHITECTURES})
            else()
                set(_COLMAP_MACOS_ARCH ${CMAKE_SYSTEM_PROCESSOR})
            endif()
            if(_COLMAP_MACOS_ARCH STREQUAL "x86_64")
                message(FATAL_ERROR "x86_64 is not supported for onnxruntime")
            endif()
            set(_onnx_archive "onnxruntime-osx-arm64-${ONNX_VERSION}.tgz")
            set(_onnx_sha256 "f4c693ad2d149b3f1b9d32ff82a481017a3c50a57e2a65f30bd2d631b45433c5")
        elseif(IS_LINUX)
            if(IS_ARM64)
                set(_onnx_archive "onnxruntime-linux-aarch64-${ONNX_VERSION}.tgz")
                set(_onnx_sha256 "19eca8c4a541089421e29d8b4818a631c615ec484ca7a41591b32ddfe276bf58")
            elseif(CUDA_ENABLED)
                set(_onnx_archive "onnxruntime-linux-x64-gpu_cuda12-${ONNX_VERSION}.tgz")
                set(_onnx_sha256 "f87f984fa2d10052b9933fbd37ca465836167a6e4452d219e24e44def720324f")
            else()
                set(_onnx_archive "onnxruntime-linux-x64-${ONNX_VERSION}.tgz")
                set(_onnx_sha256 "b7fa2a77d6781ebc9aca9efd90fd8efe7729fbefd3f484a9ba9a09f22ac4cc38")
            endif()
        elseif(IS_WINDOWS)
            if(CUDA_ENABLED)
                set(_onnx_archive "onnxruntime-win-x64-gpu_cuda12-${ONNX_VERSION}.zip")
                set(_onnx_sha256 "1a0fd941cb36410eb2dd33afd2132012b16aeb912890430de53bdf533e44f47d")
            else()
                set(_onnx_archive "onnxruntime-win-x64-${ONNX_VERSION}.zip")
                set(_onnx_sha256 "5fcb4251a7ab1fd5b9550f3f70985c05eec02927343a3a937d5a78fd7fea5c9d")
            endif()
        endif()

        FetchContent_Declare(onnxruntime
            URL ${_onnx_base_url}/${_onnx_archive}
            URL_HASH SHA256=${_onnx_sha256}
            ${_fetch_content_declare_args}
        )
        FetchContent_MakeAvailable(onnxruntime)

        # The headers, libraries, and CMake configs are staged into the binary
        # directory once. Re-stage them whenever the archive changes, so that
        # existing build directories (or cached FetchContent directories) do not
        # keep using stale files from a previous version.
        set(_onnx_stamp_file ${onnxruntime_BINARY_DIR}/colmap_onnxruntime_archive.txt)
        set(_onnx_stamp "${_onnx_archive} ${_onnx_sha256}")
        set(_onnx_prev_stamp "")
        if(EXISTS ${_onnx_stamp_file})
            file(READ ${_onnx_stamp_file} _onnx_prev_stamp)
        endif()
        if(NOT _onnx_prev_stamp STREQUAL _onnx_stamp)
            file(REMOVE_RECURSE
                ${onnxruntime_BINARY_DIR}/include
                ${onnxruntime_BINARY_DIR}/lib
                ${onnxruntime_BINARY_DIR}/lib64
                ${onnxruntime_BINARY_DIR}/share)
        endif()

        set(ONNX_INCLUDE_DIR ${onnxruntime_BINARY_DIR}/include/onnxruntime)
        if(NOT EXISTS ${ONNX_INCLUDE_DIR})
            file(MAKE_DIRECTORY ${ONNX_INCLUDE_DIR})
            file(COPY ${onnxruntime_SOURCE_DIR}/include/ DESTINATION ${ONNX_INCLUDE_DIR}/)
        endif()
        set(onnxruntime_LIB_DIR ${onnxruntime_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
        if(NOT EXISTS ${onnxruntime_LIB_DIR})
            file(MAKE_DIRECTORY ${onnxruntime_LIB_DIR})
            file(COPY ${onnxruntime_SOURCE_DIR}/lib/ DESTINATION ${onnxruntime_LIB_DIR})
            file(REMOVE_RECURSE ${onnxruntime_LIB_DIR}/cmake)
            file(REMOVE_RECURSE ${onnxruntime_LIB_DIR}/pkgconfig)
        endif()
        if(NOT IS_WINDOWS)
            set(ONNX_DATA_DIR ${onnxruntime_BINARY_DIR}/share/onnxruntime)
            if(NOT EXISTS ${ONNX_DATA_DIR})
                file(MAKE_DIRECTORY ${ONNX_DATA_DIR})
                file(COPY ${onnxruntime_SOURCE_DIR}/lib/cmake/onnxruntime/ DESTINATION ${ONNX_DATA_DIR}/cmake/)
                # The archived cmake configs reference lib/, but the actual install
                # directory depends on CMAKE_INSTALL_LIBDIR (lib/ or lib64/ depending
                # on the distro). Patch the configs to match.
                if(NOT CMAKE_INSTALL_LIBDIR STREQUAL "lib")
                    file(GLOB _onnx_cmake_configs "${ONNX_DATA_DIR}/cmake/*.cmake")
                    foreach(_config_file ${_onnx_cmake_configs})
                        file(READ "${_config_file}" _config_content)
                        string(REPLACE
                            "\${_IMPORT_PREFIX}/lib/"
                            "\${_IMPORT_PREFIX}/${CMAKE_INSTALL_LIBDIR}/"
                            _config_content "${_config_content}")
                        file(WRITE "${_config_file}" "${_config_content}")
                    endforeach()
                endif()
            endif()
            set(onnxruntime_CONFIG_DIR_HINTS ${ONNX_DATA_DIR}/cmake CACHE PATH "ONNX Runtime config directory hints")
        endif()
        file(WRITE ${_onnx_stamp_file} "${_onnx_stamp}")

        set(onnxruntime_INCLUDE_DIR_HINTS ${onnxruntime_BINARY_DIR}/include CACHE PATH "ONNX Runtime include directory hints")
        set(onnxruntime_LIBRARY_DIR_HINTS ${onnxruntime_BINARY_DIR}/lib CACHE PATH "ONNX Runtime library directory hints")
        find_package(onnxruntime ${COLMAP_FIND_TYPE})

        install(DIRECTORY "${onnxruntime_BINARY_DIR}/include/" TYPE INCLUDE)
        if(IS_WINDOWS)
            # On Windows, selectively install Libs to lib/. Always install core Libs.
            # For not supporting TensorRT/ROCM/etc. as a runtime, so not installing it intentionally.
            # The CUDA provider is loaded at runtime by onnxruntime, so only its DLL is needed.
            install(FILES
                "${onnxruntime_LIB_DIR}/onnxruntime.lib"
                "${onnxruntime_LIB_DIR}/onnxruntime_providers_shared.lib"
                TYPE LIB)
            # On Windows, selectively install DLLs to bin/. Always install core DLLs.
            # For not supporting TensorRT/ROCM/etc. as a runtime, so not installing it intentionally.
            install(FILES
                "${onnxruntime_LIB_DIR}/onnxruntime.dll"
                "${onnxruntime_LIB_DIR}/onnxruntime_providers_shared.dll"
                TYPE BIN)
            # Only install CUDA provider DLL if CUDA is enabled.
            if(CUDA_ENABLED)
                install(FILES
                    "${onnxruntime_LIB_DIR}/onnxruntime_providers_cuda.dll"
                    TYPE BIN)
            endif()
        else()
            # On Linux/macOS, selectively install library files. Always install core libraries.
            # Not supporting TensorRT/ROCM/etc. as a runtime, so not installing them.
            if(IS_MACOS)
                file(GLOB onnxruntime_CORE_LIBS
                    "${onnxruntime_LIB_DIR}/libonnxruntime.dylib"
                    "${onnxruntime_LIB_DIR}/libonnxruntime.*.dylib"
                    "${onnxruntime_LIB_DIR}/libonnxruntime_providers_shared.dylib")
                install(FILES ${onnxruntime_CORE_LIBS} TYPE LIB)
            else()
                file(GLOB onnxruntime_CORE_LIBS
                    "${onnxruntime_LIB_DIR}/libonnxruntime.so*"
                    "${onnxruntime_LIB_DIR}/libonnxruntime_providers_shared.so*")
                install(FILES ${onnxruntime_CORE_LIBS} TYPE LIB)
                # Only install CUDA provider if CUDA is enabled.
                if(CUDA_ENABLED)
                    file(GLOB onnxruntime_CUDA_LIBS
                        "${onnxruntime_LIB_DIR}/libonnxruntime_providers_cuda.so*")
                    install(FILES ${onnxruntime_CUDA_LIBS} TYPE LIB)
                endif()
            endif()
        endif()
        if(EXISTS "${onnxruntime_BINARY_DIR}/share")
            install(DIRECTORY "${onnxruntime_BINARY_DIR}/share/" TYPE DATA)
        endif()

        message(STATUS "Configuring onnxruntime... done")
    else()
        find_package(onnxruntime ${COLMAP_FIND_TYPE})
        if(NOT onnxruntime_FOUND)
            message(STATUS "Disabling ONNX support (not found)")
            set(ONNX_ENABLED OFF)
        endif()
    endif()
else()
    message(STATUS "Disabling ONNX support")
endif()

if(TARGET onnxruntime::onnxruntime)
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_ONNX_ENABLED)
    message(STATUS "Enabling ONNX support")
    # The prebuilt macOS onnxruntime binaries ship with the CoreML execution
    # provider, which accelerates ONNX inference on the GPU / Apple Neural
    # Engine. Enable it as the GPU backend on Apple platforms (CUDA is
    # unavailable there).
    if(IS_MACOS)
        list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_COREML_ENABLED)
        message(STATUS "Enabling ONNX CoreML execution provider")
    endif()
endif()

if(GUI_ENABLED)
    find_package(QT NAMES Qt5 Qt6 REQUIRED)
    set(COLMAP_QT_COMPONENTS Core OpenGL Svg Widgets)
    if(${QT_VERSION_MAJOR} GREATER_EQUAL 6)
        list(APPEND COLMAP_QT_COMPONENTS OpenGLWidgets)
    endif()
    find_package(Qt${QT_VERSION_MAJOR} ${COLMAP_FIND_TYPE} COMPONENTS ${COLMAP_QT_COMPONENTS})
    message(STATUS "Found Qt")
    message(STATUS "  Module : ${Qt${QT_VERSION_MAJOR}Core_DIR}")
    message(STATUS "  Module : ${Qt${QT_VERSION_MAJOR}OpenGL_DIR}")
    message(STATUS "  Module : ${Qt${QT_VERSION_MAJOR}Svg_DIR}")
    message(STATUS "  Module : ${Qt${QT_VERSION_MAJOR}Widgets_DIR}")
    if(${QT_VERSION_MAJOR} GREATER_EQUAL 6)
        message(STATUS "  Module : ${Qt${QT_VERSION_MAJOR}OpenGLWidgets_DIR}")
    endif()
    if(Qt5_FOUND)
        # Qt5 was built with -reduce-relocations.
        if(Qt5_POSITION_INDEPENDENT_CODE)
            set(CMAKE_POSITION_INDEPENDENT_CODE ON)
            # Workaround for Qt5 CMake config bug under Ubuntu 20.04: https://gitlab.kitware.com/cmake/cmake/-/issues/16915
            if(TARGET Qt5::Core)
                get_property(core_options TARGET Qt5::Core PROPERTY INTERFACE_COMPILE_OPTIONS)
                string(REPLACE "-fPIC" "" new_qt5_core_options "${core_options}")
                set_property(TARGET Qt5::Core PROPERTY INTERFACE_COMPILE_OPTIONS ${new_qt5_core_options})
                set_property(TARGET Qt5::Core PROPERTY INTERFACE_POSITION_INDEPENDENT_CODE "ON")
                if(NOT IS_MSVC)
                    set(CMAKE_CXX_COMPILE_OPTIONS_PIE "-fPIC")
                endif()
            endif()
        endif()
    endif()

    if(QT_FOUND)
        # Enable automatic compilation of Qt resource files.
        set(CMAKE_AUTORCC ON)
    endif()
endif()

if(GUI_ENABLED AND Qt${QT_VERSION_MAJOR}_FOUND)
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_GUI_ENABLED)
    message(STATUS "Enabling GUI support")
else()
    set(GUI_ENABLED OFF)
    message(STATUS "Disabling GUI support")
endif()

if(MVS_ENABLED)
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_MVS_ENABLED)
    message(STATUS "Enabling MVS support")
else()
    message(STATUS "Disabling MVS support")
endif()

if(OPENGL_ENABLED)
    if(NOT GUI_ENABLED)
        message(STATUS "Disabling GUI also disables OpenGL")
        set(OPENGL_ENABLED OFF)
    else()
        message(STATUS "Enabling OpenGL support")
    endif()
else()
    message(STATUS "Disabling OpenGL support")
endif()

set(GPU_ENABLED OFF)
if(OPENGL_ENABLED OR CUDA_ENABLED OR HIP_ENABLED)
    list(APPEND COLMAP_COMPILE_DEFINITIONS COLMAP_GPU_ENABLED)
    message(STATUS "Enabling GPU support (OpenGL: ${OPENGL_ENABLED}, CUDA: ${CUDA_ENABLED}, HIP: ${HIP_ENABLED})")
    set(GPU_ENABLED ON)
endif()
