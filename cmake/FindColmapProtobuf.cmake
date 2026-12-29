# SPDX-License-Identifier: BSD-3-Clause

# Locate Protobuf >= 32.0 (Edition 2024) via CONFIG mode, or fall back to
# building pinned Abseil + Protobuf into a COLMAP-private install prefix when
# FETCH_PROTOBUF is ON (mirroring FETCH_BOOST).
# Named FindColmapProtobuf.cmake so it never shadows CMake's FindProtobuf.

set(COLMAP_MIN_PROTOBUF_VERSION "32.0")

# Protobuf's config-version compares against the C++ ABI epoch (e.g. 6/7)
# while reporting release versions (e.g. 33.4.0); strip ABI prefixes (< 20).
macro(_colmap_normalize_pb_version raw_ver out_var)
    string(REGEX REPLACE "^1?[0-9]\\.([0-9]+\\.[0-9]+)$" "\\1" ${out_var} "${raw_ver}")
endmacro()

# Probe installed CONFIG versions without defining colliding protobuf::* targets.
function(_colmap_probe_system_protobuf out_config_dir)
    set(_saved_dir "${protobuf_DIR}")
    find_package(protobuf 999.0 CONFIG QUIET)
    set(_found_dir "")
    list(LENGTH protobuf_CONSIDERED_VERSIONS _n_ver)
    list(LENGTH protobuf_CONSIDERED_CONFIGS _n_cfg)
    if(_n_ver EQUAL _n_cfg AND _n_ver GREATER 0)
        math(EXPR _last "${_n_ver} - 1")
        foreach(_i RANGE 0 ${_last})
            list(GET protobuf_CONSIDERED_VERSIONS ${_i} _ver)
            _colmap_normalize_pb_version("${_ver}" _ver)
            if("${_ver}" VERSION_GREATER_EQUAL "${COLMAP_MIN_PROTOBUF_VERSION}")
                list(GET protobuf_CONSIDERED_CONFIGS ${_i} _cfg)
                get_filename_component(_found_dir "${_cfg}" DIRECTORY)
                break()
            endif()
        endforeach()
    endif()
    if(_saved_dir)
        set(protobuf_DIR "${_saved_dir}" CACHE PATH "" FORCE)
    else()
        unset(protobuf_DIR CACHE)
    endif()
    set(${out_config_dir} "${_found_dir}" PARENT_SCOPE)
endfunction()

# Fetch pinned static PIC Abseil + Protobuf into a COLMAP-private install subdir.
function(_colmap_fetch_protobuf)
    include(FetchContent)
    set(_absl_version "20250512.1")
    set(_protobuf_version "33.4")

    set(_subdir "colmap/thirdparty/protobuf")
    set(CMAKE_INSTALL_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}/${_subdir}")
    set(CMAKE_INSTALL_LIBDIR "${CMAKE_INSTALL_LIBDIR}/${_subdir}")
    set(CMAKE_INSTALL_BINDIR "${CMAKE_INSTALL_LIBDIR}/bin")

    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_TESTING OFF)
    set(ABSL_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
    message(STATUS "Configuring Abseil ${_absl_version} for Protobuf...")
    FetchContent_Declare(absl
        URL https://github.com/abseil/abseil-cpp/releases/download/${_absl_version}/abseil-cpp-${_absl_version}.tar.gz
        URL_HASH SHA256=9b7a064305e9fd94d124ffa6cc358592eb42b5da588fb4e07d09254aa40086db
        SYSTEM)
    FetchContent_MakeAvailable(absl)

    set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(protobuf_MSVC_STATIC_RUNTIME OFF CACHE BOOL "" FORCE)
    set(protobuf_WITH_ZLIB OFF CACHE BOOL "" FORCE)
    message(STATUS "Configuring Protobuf ${_protobuf_version}...")
    FetchContent_Declare(protobuf
        URL https://github.com/protocolbuffers/protobuf/releases/download/v${_protobuf_version}/protobuf-${_protobuf_version}.tar.gz
        URL_HASH SHA256=bc670a4e34992c175137ddda24e76562bb928f849d712a0e3c2fb2e19249bea1
        SYSTEM)
    FetchContent_MakeAvailable(protobuf)

    set(COLMAP_PROTOBUF_INSTALL_CMAKE_ROOT "${CMAKE_INSTALL_LIBDIR}/cmake" PARENT_SCOPE)
    message(STATUS "Configuring Protobuf ${_protobuf_version}... done")
endfunction()

if(NOT DEFINED COLMAP_PROTOBUF_FROM_SYSTEM)
    _colmap_probe_system_protobuf(_colmap_pb_config_dir)
    set(COLMAP_PROTOBUF_FROM_SYSTEM FALSE)
    if(_colmap_pb_config_dir)
        find_package(protobuf CONFIG QUIET
                     PATHS "${_colmap_pb_config_dir}" NO_DEFAULT_PATH)
        if(protobuf_FOUND)
            if(NOT TARGET protobuf::libprotobuf OR NOT TARGET protobuf::protoc)
                message(FATAL_ERROR
                        "Found Protobuf ${protobuf_VERSION} at ${_colmap_pb_config_dir}, "
                        "but protobuf::libprotobuf or protobuf::protoc is missing.")
            endif()
            set(COLMAP_PROTOBUF_FROM_SYSTEM TRUE)
            message(STATUS "Using system Protobuf ${protobuf_VERSION}")
        endif()
    endif()
elseif(COLMAP_PROTOBUF_FROM_SYSTEM)
    if(NOT TARGET protobuf::libprotobuf OR
       (NOT DEFINED protobuf_VERSION AND NOT DEFINED Protobuf_VERSION))
        find_package(protobuf ${COLMAP_FIND_TYPE} CONFIG)
    endif()
    set(_colmap_raw_pb_ver "${protobuf_VERSION}")
    if(NOT _colmap_raw_pb_ver)
        set(_colmap_raw_pb_ver "${Protobuf_VERSION}")
    endif()
    _colmap_normalize_pb_version("${_colmap_raw_pb_ver}" _colmap_pb_ver)
    if("${_colmap_pb_ver}" VERSION_LESS "${COLMAP_MIN_PROTOBUF_VERSION}")
        message(FATAL_ERROR
                "COLMAP requires Protobuf >= ${COLMAP_MIN_PROTOBUF_VERSION} "
                "(Edition 2024), but found Protobuf ${_colmap_raw_pb_ver}.")
    endif()
    message(STATUS "Using system Protobuf ${_colmap_raw_pb_ver}")
endif()

if(NOT COLMAP_PROTOBUF_FROM_SYSTEM)
    if(COLMAP_PROTOBUF_VENDORED_CMAKE_DIR)
        foreach(_pkg absl utf8_range protobuf)
            find_package(${_pkg} ${COLMAP_FIND_TYPE} CONFIG
                         PATHS "${COLMAP_PROTOBUF_VENDORED_CMAKE_DIR}/${_pkg}"
                         NO_DEFAULT_PATH)
        endforeach()
        message(STATUS
                "Using Protobuf vendored by COLMAP at ${COLMAP_PROTOBUF_VENDORED_CMAKE_DIR}")
    elseif(FETCH_PROTOBUF)
        _colmap_fetch_protobuf()
    else()
        message(FATAL_ERROR
                "No Protobuf >= ${COLMAP_MIN_PROTOBUF_VERSION} (Edition 2024) was "
                "found and FETCH_PROTOBUF is OFF. Upgrade Protobuf or set "
                "-DFETCH_PROTOBUF=ON.")
    endif()
endif()
