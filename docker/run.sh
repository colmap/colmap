#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

# Check if any argument is provided.
if [ $# -eq 0 ]; then
    echo "Usage: $0 <host_directory>"
    echo "Example: $0 ../dataset/"
    exit 1
fi

HOST_DIR=$(realpath "$1")
if [ ! -d "$HOST_DIR" ]; then
    echo "Error: Directory '$HOST_DIR' does not exist." >&2
    exit 1
fi

DOCKER_REPOSITORY="${COLMAP_DOCKER_REPOSITORY:-colmap/colmap}"

# The registry tag is a multi-architecture manifest, so Docker pulls the right variant.
LOCAL_IMAGE="colmap:latest"
REGISTRY_IMAGE="${DOCKER_REPOSITORY}:latest"

if ! docker info >/dev/null 2>&1; then
    echo "Cannot access the Docker daemon. You need administrator privileges to configure Docker access." >&2
    exit 1
fi

if docker image inspect "$LOCAL_IMAGE" >/dev/null 2>&1; then
    echo "Using local COLMAP Docker image..."
    COLMAP_IMAGE="$LOCAL_IMAGE"
else
    echo "Local COLMAP image not found, pulling official image..."
    docker pull "$REGISTRY_IMAGE"
    COLMAP_IMAGE="$REGISTRY_IMAGE"
fi

echo "Running COLMAP container with directory: $HOST_DIR"

USER_ARGS=(
    --user "$(id -u):$(id -g)"
    -e HOME=/tmp
)
read -r -a HOST_GROUP_IDS <<< "$(id -G)"
for group_id in "${HOST_GROUP_IDS[@]}"; do
    USER_ARGS+=( --group-add "$group_id" )
done

# GPU access is used when available and the container falls back to CPU mode with a warning.
#   COLMAP_DOCKER_CPU_ONLY=1    skip the GPU test and run on the CPU
#   COLMAP_DOCKER_REQUIRE_GPU=1 fail instead of falling back to the CPU
if [[ "${COLMAP_DOCKER_CPU_ONLY:-0}" == "1" && "${COLMAP_DOCKER_REQUIRE_GPU:-0}" == "1" ]]; then
    echo "Error: COLMAP_DOCKER_CPU_ONLY=1 and COLMAP_DOCKER_REQUIRE_GPU=1 contradict each other." >&2
    exit 1
fi

USE_GPU=0
if [[ "${COLMAP_DOCKER_CPU_ONLY:-0}" == "1" ]]; then
    echo "Starting in explicit CPU-only mode."
else
    echo "Testing NVIDIA GPU access..."
    if gpu_output=$(docker run --rm --gpus all "${USER_ARGS[@]}" "${COLMAP_IMAGE}" nvidia-smi 2>&1); then
        USE_GPU=1
        echo "GPU access OK."
    elif [[ "${COLMAP_DOCKER_REQUIRE_GPU:-0}" == "1" ]]; then
        echo "Error: GPU access failed and COLMAP_DOCKER_REQUIRE_GPU=1 is set." >&2
        echo "$gpu_output" | tail -n 5 >&2
        exit 1
    else
        echo "Warning: GPU access failed, continuing in CPU mode." >&2
        echo "         Check the NVIDIA Container Toolkit, or set COLMAP_DOCKER_REQUIRE_GPU=1 to make this an error." >&2
        echo "$gpu_output" | tail -n 5 | sed 's/^/         /' >&2
    fi
fi

# --- Build Docker Arguments ---
DOCKER_ARGS=(
    -it --rm
    "${USER_ARGS[@]}"
    -v "${HOST_DIR}:/working"
    -w /working
)
if [[ "$USE_GPU" == "1" ]]; then
    DOCKER_ARGS+=( --gpus all )
fi

# --- Execute the Container ---
# Always start an interactive bash shell.
echo "Starting interactive bash shell..."
docker run "${DOCKER_ARGS[@]}" "${COLMAP_IMAGE}" bash