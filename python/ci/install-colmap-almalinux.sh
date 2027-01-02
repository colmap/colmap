#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause

set -e -x
uname -a
CURRDIR=$(pwd)

export PATH="/usr/bin:/usr/sbin"

# Install config manager and EPEL release
yum install -y dnf-plugins-core epel-release
# Enable the PowerTools repository (required for ninja-build)
yum config-manager --set-enabled powertools

# Install toolchain under AlmaLinux 8,
# see https://almalinux.pkgs.org/8/almalinux-appstream-x86_64/
yum install -y \
    gcc-toolset-12-gcc \
    gcc-toolset-12-gcc-c++ \
    gcc-toolset-12-gcc-gfortran \
    kernel-headers \
    perl-IPC-Cmd \
    scl-utils \
    git \
    cmake3 \
    ninja-build \
    curl \
    zip \
    unzip \
    tar \
    perl \
    libXmu-devel \
    libXi-devel \
    mesa-libGL-devel \
    mesa-libGLU-devel

CUDA_ARCHITECTURES="all-major"
if [ "${BUILD_CUDA_ENABLED}" = "true" ] || [ "${BUILD_CUDA_ENABLED}" = "ON" ]; then
    CUDA_MAJOR="${BUILD_CUDA_VERSION:-12}"
    case "${CUDA_MAJOR}" in
        12)
            CUDA_PKG_VERSION="12-9"
            CUDA_DIR_VERSION="12.9"
            CUDA_ARCHITECTURES="75-real;80-real;86-real;89-real;90"
            ;;
        13)
            CUDA_PKG_VERSION="13-5"
            CUDA_DIR_VERSION="13.5"
            # AlmaLinux 8 ships CMake 3.26, which predates CUDA 13 and would
            # expand "all-major" to include compute_50/60/70 (removed in CUDA 13).
            CUDA_ARCHITECTURES="75-real;80-real;90-real;100-real;120"
            ;;
        *)
            echo "Unsupported BUILD_CUDA_VERSION: ${CUDA_MAJOR}" >&2
            exit 1
            ;;
    esac
    yum config-manager --add-repo \
        https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
    yum install -y \
        "cuda-minimal-build-${CUDA_PKG_VERSION}" \
        "libcurand-devel-${CUDA_PKG_VERSION}" \
        "libcublas-devel-${CUDA_PKG_VERSION}" \
        "libcusolver-devel-${CUDA_PKG_VERSION}" \
        "libcusparse-devel-${CUDA_PKG_VERSION}" \
        "libnvjitlink-devel-${CUDA_PKG_VERSION}"
fi

source scl_source enable gcc-toolset-12

CUDA_HOME="/usr/local/cuda"
if [ ! -d "${CUDA_HOME}" ] && [ -n "${CUDA_DIR_VERSION:-}" ] && [ -d "${CUDA_HOME}-${CUDA_DIR_VERSION}" ]; then
    ln -s "${CUDA_HOME}-${CUDA_DIR_VERSION}" "${CUDA_HOME}"
fi
if [ -d "${CUDA_HOME}" ]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
    echo "${CUDA_HOME}/lib64" > /etc/ld.so.conf.d/cuda.conf
    ldconfig
fi

# ccache shipped by CentOS is too old so we download and cache it.
COMPILER_TOOLS_DIR="${CONTAINER_COMPILER_CACHE_DIR}/bin"
mkdir -p ${COMPILER_TOOLS_DIR}
if [ ! -f "${COMPILER_TOOLS_DIR}/ccache" ]; then
    FILE="ccache-4.14.1-linux-x86_64-glibc"
    curl -sSLO https://github.com/ccache/ccache/releases/download/v4.14.1/${FILE}.tar.xz
    tar -xf ${FILE}.tar.xz
    cp ${FILE}/ccache ${COMPILER_TOOLS_DIR}
fi
export PATH="${COMPILER_TOOLS_DIR}:${PATH}"
ln -sf ${COMPILER_TOOLS_DIR}/ccache /usr/local/bin/ccache
ccache --zero-stats

# Setup vcpkg
VCPKG_COMMIT=$(sed -n 's/.*"baseline":[[:space:]]*"\([^"]*\)".*/\1/p' "${CURRDIR}/vcpkg-configuration.json" | head -n 1)
test -n "${VCPKG_COMMIT}"
git clone https://github.com/microsoft/vcpkg ${VCPKG_INSTALLATION_ROOT}
cd ${VCPKG_INSTALLATION_ROOT}
git checkout "${VCPKG_COMMIT}"
./bootstrap-vcpkg.sh
./vcpkg integrate install

if [ -z "${BUILD_ONNX_ENABLED:-}" ]; then
    if ([ "${BUILD_CUDA_ENABLED}" = "true" ] || [ "${BUILD_CUDA_ENABLED}" = "ON" ]) && [ "${CUDA_MAJOR:-12}" = "12" ]; then
        BUILD_ONNX_ENABLED=OFF
    else
        BUILD_ONNX_ENABLED=ON
    fi
fi

# Build COLMAP
cd ${CURRDIR}
mkdir build && cd build
cmake3 .. -GNinja \
    -DCUDA_ENABLED="${BUILD_CUDA_ENABLED}" \
    -DCASPAR_ENABLED="${BUILD_CUDA_ENABLED}" \
    -DCUNLS_ENABLED="${BUILD_CUDA_ENABLED}" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    -DONNX_ENABLED="${BUILD_ONNX_ENABLED}" \
    -DGUI_ENABLED=OFF \
    -DCGAL_ENABLED=OFF \
    -DLSD_ENABLED=OFF \
    -DCCACHE_ENABLED=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja \
    -DCMAKE_TOOLCHAIN_FILE="${CMAKE_TOOLCHAIN_FILE}" \
    -DVCPKG_TARGET_TRIPLET="${VCPKG_TARGET_TRIPLET}" \
    -DCMAKE_EXE_LINKER_FLAGS_INIT="-ldl" \
    -DFETCHCONTENT_BASE_DIR="${FETCHCONTENT_BASE_DIR}"
ninja install

ccache --show-stats --verbose
