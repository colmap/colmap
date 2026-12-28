# SPDX-License-Identifier: BSD-3-Clause

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$PSNativeCommandUseErrorActionPreference = $true

$CURRDIR = $PWD

$COMPILER_TOOLS_DIR = "${env:COMPILER_CACHE_DIR}/bin"
New-Item -ItemType Directory -Force -Path ${COMPILER_TOOLS_DIR}
$env:Path = "${COMPILER_TOOLS_DIR};" + $env:Path

If (!(Test-Path -path "${COMPILER_TOOLS_DIR}/ccache.exe" -PathType Leaf)) {
    .github/workflows/install-ccache.ps1 -Destination "${COMPILER_TOOLS_DIR}"
}
ccache --zero-stats

# Setup vcpkg
cd ${CURRDIR}
$vcpkgCommit = (Get-Content -Raw vcpkg-configuration.json | ConvertFrom-Json).'default-registry'.baseline
if (-not $vcpkgCommit) {
    throw "Failed to read vcpkg baseline commit from vcpkg-configuration.json"
}
Write-Host "Checking out vcpkg baseline commit: $vcpkgCommit"
git clone https://github.com/microsoft/vcpkg ${env:VCPKG_INSTALLATION_ROOT}
cd ${env:VCPKG_INSTALLATION_ROOT}
git checkout $vcpkgCommit
./bootstrap-vcpkg.bat

cd ${CURRDIR}
& "./scripts/shell/enter_vs_dev_shell.ps1"
& "${env:VCPKG_ROOT}/vcpkg.exe" integrate install

$BUILD_ONNX_ENABLED = if ($env:BUILD_ONNX_ENABLED) { $env:BUILD_ONNX_ENABLED } else { "ON" }

# Build COLMAP
mkdir build
cd build
cmake .. `
    -GNinja `
    -DCMAKE_MAKE_PROGRAM=ninja `
    -DCUDA_ENABLED="OFF" `
    -DONNX_ENABLED="${BUILD_ONNX_ENABLED}" `
    -DGUI_ENABLED="OFF" `
    -DCGAL_ENABLED="OFF" `
    -DLSD_ENABLED="OFF" `
    -DCMAKE_BUILD_TYPE="Release" `
    -DCMAKE_TOOLCHAIN_FILE="${env:CMAKE_TOOLCHAIN_FILE}" `
    -DVCPKG_TARGET_TRIPLET="${env:VCPKG_TARGET_TRIPLET}" `
    -DFETCHCONTENT_BASE_DIR="${env:FETCHCONTENT_BASE_DIR}"
ninja install

ccache --show-stats --verbose
