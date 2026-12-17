# syntax=docker/dockerfile:1

ARG UBUNTU_VERSION=24.04
ARG NVIDIA_CUDA_VERSION=12.9.2

#
# Docker builder stage.
#
FROM nvidia/cuda:${NVIDIA_CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

# Set by BuildKit: amd64 or arm64.
ARG TARGETARCH

ARG CUDA_ARCHITECTURES="75;80;86;87;89;90;100;120;121"
ARG CCACHE_MAXSIZE=500M
ENV QT_XCB_GL_INTEGRATION=xcb_egl
ENV CCACHE_DIR=/colmap/build/.ccache
ENV CCACHE_BASEDIR=/colmap
ENV CCACHE_COMPILERCHECK=content
ENV CCACHE_MAXSIZE=${CCACHE_MAXSIZE}
ENV CCACHE_NOHASHDIR=true

# Prevent stop building ubuntu at time zone selection.
ENV DEBIAN_FRONTEND=noninteractive

# Prepare and empty machine for building.
RUN apt-get update && \
    apt-get install -y \
        ccache \
        cmake \
        ninja-build \
        build-essential \
        libboost-program-options-dev \
        libboost-graph-dev \
        libboost-system-dev \
        libeigen3-dev \
        libopenimageio-dev \
        openimageio-tools \
        libmetis-dev \
        libgoogle-glog-dev \
        libgtest-dev \
        libgmock-dev \
        libsqlite3-dev \
        libglew-dev \
        qt6-base-dev \
        libqt6opengl6-dev \
        libqt6openglwidgets6 \
        qt6-svg-dev \
        libcgal-dev \
        libceres-dev \
        libcurl4-openssl-dev \
        libssl-dev && \
    # BLAS/LAPACK for Ceres. amd64 uses Intel MKL. Ubuntu publishes MKL for amd64 only, so arm64
    # uses the OpenMP build of OpenBLAS (the variant COLMAP's install guide recommends) and makes
    # it the system BLAS/LAPACK.
    case "${TARGETARCH}" in \
        amd64) \
            apt-get install -y libmkl-full-dev ;; \
        arm64) \
            apt-get install -y libopenblas-openmp-dev && \
            multiarch="$(uname -m)-linux-gnu" && \
            for lib in libblas.so libblas.so.3 liblapack.so liblapack.so.3 libopenblas.so; do \
                update-alternatives --set "${lib}-${multiarch}" "/usr/lib/${multiarch}/openblas-openmp/${lib}"; \
            done ;; \
        *) \
            echo "Unsupported TARGETARCH '${TARGETARCH}'" >&2; exit 1 ;; \
    esac

# Fix issue in Ubuntu's openimageio CMake config.
# We don't depend on any of openimageio's OpenCV functionality,
# but it still requires the OpenCV include directory to exist.
RUN mkdir -p /usr/include/opencv4

# Copy source into the image.
COPY . /colmap

# Build and install COLMAP.
RUN --mount=type=cache,target=/colmap/build/.ccache \
    cd /colmap && \
    ccache --zero-stats && \
    mkdir -p build && cd build && \
    cmake .. \
        -GNinja \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
        -DCMAKE_INSTALL_PREFIX=/colmap-install \
        $(if [ "${TARGETARCH}" = "arm64" ]; then echo -DBLA_VENDOR=OpenBLAS; else echo -DBLA_VENDOR=Intel10_64lp; fi) && \
    ninja install && \
    ccache --show-stats

#
# Stage to export build caches for CI round-tripping via actions/cache.
#
FROM scratch AS cache-export
COPY --from=builder /colmap/build/.ccache/ /.ccache/

#
# Docker runtime stage.
#
FROM nvidia/cuda:${NVIDIA_CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

# Set by BuildKit: amd64 or arm64.
ARG TARGETARCH

# Minimal dependencies to run COLMAP binary compiled in the builder stage.
# Note: this reduces the size of the final image considerably, since all the
# build dependencies are not needed.
RUN apt-get update && \
    apt-get install -y --no-install-recommends --no-install-suggests \
        libboost-program-options1.83.0 \
        libc6 \
        libomp5 \
        libopengl0 \
        libmetis5 \
        libceres4t64 \
        libopenimageio2.4t64 \
        libgcc-s1 \
        libgl1 \
        libglew2.2 \
        libgoogle-glog0v6t64 \
        libqt6core6 \
        libqt6gui6 \
        libqt6widgets6 \
        libqt6openglwidgets6 \
        libqt6svg6 \
        libcurl4 \
        libssl3t64 && \
    case "${TARGETARCH}" in \
        amd64) \
            apt-get install -y --no-install-recommends --no-install-suggests \
                libmkl-locale libmkl-intel-lp64 libmkl-intel-thread libmkl-core ;; \
        arm64) \
            apt-get install -y --no-install-recommends --no-install-suggests libopenblas0-openmp && \
            multiarch="$(uname -m)-linux-gnu" && \
            for lib in libblas.so.3 liblapack.so.3; do \
                update-alternatives --set "${lib}-${multiarch}" "/usr/lib/${multiarch}/openblas-openmp/${lib}"; \
            done ;; \
        *) \
            echo "Unsupported TARGETARCH '${TARGETARCH}'" >&2; exit 1 ;; \
    esac && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Copy all files from /colmap-install/ in the builder stage to /usr/local/ in
# the runtime stage. This simulates installing COLMAP in the default location
# (/usr/local/), which simplifies environment variables. It also allows the user
# of this Docker image to use it as a base image for compiling against COLMAP as
# a library. For instance, CMake will be able to find COLMAP easily with the
# command: find_package(COLMAP REQUIRED).
COPY --from=builder /colmap-install/ /usr/local/
