#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

# Build COLMAP Docker image from the repository root.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

case "$(uname -m)" in
    aarch64|arm64)
        TARGET_PLATFORM="linux/arm64"
        CUDA_VERSION="13.0.3"
        ;;
    x86_64|amd64)
        TARGET_PLATFORM="linux/amd64"
        CUDA_VERSION="12.9.2"
        ;;
    *)
        echo "Unsupported build host architecture: $(uname -m)" >&2
        exit 1
        ;;
esac

# The GPU architectures default to the value in the Dockerfile. Override them with, for example,
#   CUDA_ARCHITECTURES=75 ./build.sh
BUILD_ARGS=(--build-arg NVIDIA_CUDA_VERSION="$CUDA_VERSION")
if [[ -n "${CUDA_ARCHITECTURES:-}" ]]; then
    BUILD_ARGS+=(--build-arg CUDA_ARCHITECTURES="$CUDA_ARCHITECTURES")
fi

docker build "$REPO_ROOT" \
    -f "$REPO_ROOT/docker/Dockerfile" \
    --platform "$TARGET_PLATFORM" \
    "${BUILD_ARGS[@]}" \
    -t colmap:latest
