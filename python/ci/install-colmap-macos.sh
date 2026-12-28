#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause

set -x -e
CURRDIR=$(pwd)

brew uninstall cmake  # Workaround for CI failures.
brew install git cmake ninja gfortran ccache libomp
brew link --force libomp
ccache --zero-stats

sudo xcode-select --reset

# When building lapack-reference, vcpkg/cmake looks for gfortran.
if ! command -v gfortran >/dev/null 2>&1; then
    gfortran_bin=$(compgen -c gfortran- | sort -V | tail -n 1)
    ln -sf "$(command -v "$gfortran_bin")" "$(dirname "$(command -v "$gfortran_bin")")/gfortran"
fi

# Setup vcpkg
VCPKG_COMMIT=$(sed -n 's/.*"baseline":[[:space:]]*"\([^"]*\)".*/\1/p' "${CURRDIR}/vcpkg-configuration.json" | head -n 1)
test -n "${VCPKG_COMMIT}"
git clone https://github.com/microsoft/vcpkg ${VCPKG_INSTALLATION_ROOT}
cd ${VCPKG_INSTALLATION_ROOT}
git checkout "${VCPKG_COMMIT}"
./bootstrap-vcpkg.sh
./vcpkg integrate install

# Build COLMAP
cd ${CURRDIR}
"$(brew --prefix cmake)/bin/cmake" \
    -S . -B build/ \
    -GNinja \
    -DCUDA_ENABLED=OFF \
    -DONNX_ENABLED="${BUILD_ONNX_ENABLED:-ON}" \
    -DGUI_ENABLED=OFF \
    -DCGAL_ENABLED=OFF \
    -DLSD_ENABLED=OFF \
    -DCCACHE_ENABLED=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_MAKE_PROGRAM="$(brew --prefix ninja)/bin/ninja" \
    -DCMAKE_TOOLCHAIN_FILE="${CMAKE_TOOLCHAIN_FILE}" \
    -DVCPKG_TARGET_TRIPLET="${VCPKG_TARGET_TRIPLET}" \
    -DCMAKE_OSX_ARCHITECTURES="${CMAKE_OSX_ARCHITECTURES}" \
    -DFETCHCONTENT_BASE_DIR="${FETCHCONTENT_BASE_DIR}" \
    `if [[ ${CIBW_ARCHS_MACOS} == "arm64" ]]; then echo "-DSIMD_ENABLED=OFF"; fi`
cmake --build build/
sudo cmake --install build/

# Strip the third-party Developer ID signature from the prebuilt onnxruntime
# dylib and ad-hoc sign it so delocate-wheel's `codesign --force --sign -`
# does not fail when replacing the timestamped signature in place.
for dylib in /usr/local/lib/libonnxruntime*.dylib; do
    if [ -f "${dylib}" ] && [ ! -L "${dylib}" ]; then
        sudo codesign --remove-signature "${dylib}"
        sudo codesign --force --sign - "${dylib}"
    fi
done

ccache --show-stats --verbose
