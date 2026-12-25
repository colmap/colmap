#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

usage() {
    echo "Usage: $0 [--preflight | --install | --help]"
    echo "Without an option, show an interactive mode menu."
    echo "--preflight checks driver compatibility and Docker GPU access."
    echo "--install installs the NVIDIA Container Toolkit; it does not install drivers."
}

get_driver_version() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "nvidia-smi is unavailable. You need administrator privileges to check the NVIDIA driver installation." >&2
        return 1
    fi

    local driver_versions
    if ! driver_versions="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits)"; then
        echo "Could not query the NVIDIA driver version." >&2
        return 1
    fi

    local driver_version="${driver_versions%%$'\n'*}"
    if [[ ! "$driver_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "Unexpected NVIDIA driver version: '$driver_version'." >&2
        return 1
    fi

    echo "$driver_version"
}

version_at_least() {
    local actual="$1"
    local required="$2"
    local actual_major actual_minor actual_patch
    local required_major required_minor required_patch

    if [[ "$actual" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
        actual_major="${BASH_REMATCH[1]}"
        actual_minor="${BASH_REMATCH[2]}"
        actual_patch="${BASH_REMATCH[3]}"
    else
        return 2
    fi

    if [[ "$required" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
        required_major="${BASH_REMATCH[1]}"
        required_minor="${BASH_REMATCH[2]}"
        required_patch="${BASH_REMATCH[3]}"
    else
        return 2
    fi

    if (( 10#$actual_major > 10#$required_major )); then
        return 0
    elif (( 10#$actual_major < 10#$required_major )); then
        return 1
    fi

    if (( 10#$actual_minor > 10#$required_minor )); then
        return 0
    elif (( 10#$actual_minor < 10#$required_minor )); then
        return 1
    fi

    (( 10#$actual_patch >= 10#$required_patch ))
}

get_compatible_cuda_version() {
    local driver_version="$1"

    if version_at_least "$driver_version" "580.65.06"; then
        echo "13.0.3"
    elif version_at_least "$driver_version" "575.57.08"; then
        echo "12.9.2"
    elif version_at_least "$driver_version" "570.124.06"; then
        echo "12.8.1"
    elif version_at_least "$driver_version" "565.57.01"; then
        echo "12.7.1"
    elif version_at_least "$driver_version" "560.35.05"; then
        echo "12.6.3"
    elif version_at_least "$driver_version" "555.42.06"; then
        echo "12.5.1"
    elif version_at_least "$driver_version" "550.54.15"; then
        echo "12.4.1"
    elif version_at_least "$driver_version" "545.23.08"; then
        echo "12.3.2"
    elif version_at_least "$driver_version" "535.104.05"; then
        echo "12.2.2"
    elif version_at_least "$driver_version" "530.30.02"; then
        echo "12.1.1"
    elif version_at_least "$driver_version" "525.85.12"; then
        echo "12.0.1"
    elif version_at_least "$driver_version" "520.61.05"; then
        echo "11.8.0"
    else
        echo "NVIDIA driver $driver_version is too old for the supported CUDA releases." >&2
        return 1
    fi
}

get_build_cuda_version() {
    case "$(uname -m)" in
        aarch64|arm64)
            echo "13.0.3"
            ;;
        x86_64|amd64)
            echo "12.9.2"
            ;;
        *)
            echo "Unsupported host architecture: $(uname -m)" >&2
            return 1
            ;;
    esac
}

get_minimum_driver_version() {
    case "$1" in
        13.0.3) echo "580.65.06" ;;
        12.9.2) echo "575.57.08" ;;
        *)
            echo "No minimum driver version is configured for CUDA $1." >&2
            return 1
            ;;
    esac
}

check_driver_compatibility() {
    local driver_version compatible_cuda_version build_cuda_version minimum_driver_version
    driver_version="$(get_driver_version)" || return 1
    compatible_cuda_version="$(get_compatible_cuda_version "$driver_version")" || return 1
    build_cuda_version="$(get_build_cuda_version)" || return 1

    echo "NVIDIA driver $driver_version supports CUDA up to $compatible_cuda_version."
    if ! version_at_least "$compatible_cuda_version" "$build_cuda_version"; then
        minimum_driver_version="$(get_minimum_driver_version "$build_cuda_version")" || return 1
        echo "This build targets CUDA $build_cuda_version, which requires driver $minimum_driver_version or newer." >&2
        echo "Ask an administrator to update the host driver; this script does not change it." >&2
        return 1
    fi

    echo "The CUDA $build_cuda_version build target is compatible with the host driver."
}

preflight() {
    echo "Checking NVIDIA driver compatibility, Docker and GPU user access."

    check_driver_compatibility || return 1

    if ! command -v docker >/dev/null 2>&1; then
        echo "Docker is not installed. You need adminstrator privileges to install and configure it." >&2
        return 1
    fi

    if ! docker info >/dev/null 2>&1; then
        echo "Cannot access the Docker daemon. You need adminstrator privileges to configure Docker access." >&2
        return 1
    fi

    local cuda_version
    cuda_version="$(get_build_cuda_version)"

    local -a user_args=(--user "$(id -u):$(id -g)")
    local -a host_group_ids=()
    read -r -a host_group_ids <<< "$(id -G)"
    for group_id in "${host_group_ids[@]}"; do
        user_args+=(--group-add "$group_id")
    done

    if ! docker run --rm --gpus all "${user_args[@]}" \
        "nvidia/cuda:${cuda_version}-base-ubuntu24.04" nvidia-smi; then
        echo "NVIDIA GPU access failed. You need adminstrator privileges to check the host driver and NVIDIA Container Toolkit." >&2
        return 1
    fi

    echo "Docker and NVIDIA GPU access are ready."
}

install_toolkit() {
    if (( EUID == 0 )); then
        echo "Run this script as your regular user to check for GPU access; the script elevates installation commands automatically." >&2
        return 1
    fi

    if [[ ! -r /etc/os-release ]]; then
        echo "Cannot identify the operating system." >&2
        return 1
    fi
    # shellcheck disable=SC1091
    source /etc/os-release
    if [[ "${ID:-}" != "ubuntu" ]]; then
        echo "This installation mode supports Ubuntu only." >&2
        return 1
    fi

    if ! command -v docker >/dev/null 2>&1; then
        echo "Docker is not installed. You need adminstrator privileges to install Docker first." >&2
        return 1
    fi

    for dependency in curl gpg sed; do
        if ! command -v "$dependency" >/dev/null 2>&1; then
            echo "Required command '$dependency' is missing. You need adminstrator privileges to install it." >&2
            return 1
        fi
    done

    if ! command -v sudo >/dev/null 2>&1; then
        echo "sudo is not available. You need adminstrator privileges to install the toolkit." >&2
        return 1
    fi

    check_driver_compatibility || return 1

    echo "This installs NVIDIA Container Toolkit, configures Docker, and restarts Docker."
    echo "It does not install or update the NVIDIA driver."
    if [[ ! -t 0 ]]; then
        echo "An interactive terminal is required to confirm installation." >&2
        return 1
    fi
    read -r -p "Continue? [y/N] " confirmation
    case "$confirmation" in
        [yY]|[yY][eE][sS])
            ;;
        *)
            echo "Installation cancelled."
            return 0
            ;;
    esac

    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
        sudo gpg --dearmor --yes \
            -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker

    echo "Toolkit installation complete; checking GPU access."
    preflight
}

if (($# > 1)); then
    usage >&2
    exit 2
fi

mode="${1:-}"
if [[ -z "$mode" ]]; then
    if [[ ! -t 0 ]]; then
        echo "An interactive terminal is required when no mode is specified." >&2
        usage >&2
        exit 2
    fi
    echo "Select setup mode:"
    echo "  1) Preflight check (no host changes)"
    echo "  2) Install NVIDIA Container Toolkit"
    echo "     (admin access; changes Docker config and restarts Docker; no driver update)"
    echo "  3) Exit"
    if ! read -r -p "Choice [1-3]: " choice; then
        echo "Could not read the mode selection." >&2
        exit 2
    fi
    case "$choice" in
        1) mode="preflight" ;;
        2) mode="install" ;;
        3) exit 0 ;;
        *)
            echo "Invalid selection: $choice" >&2
            exit 2
            ;;
    esac
fi

case "$mode" in
    preflight|--preflight)
        preflight
        ;;
    install|--install)
        install_toolkit
        ;;
    --help|-h)
        usage
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        usage >&2
        exit 2
        ;;
esac
