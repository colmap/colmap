#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause

# This script creates a deployable package of COLMAP for macOS.

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 /path/to/colmap" >&2
    exit 1
fi

BINARY_PATH=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ICON_SOURCE="$SCRIPT_DIR/../../src/colmap/ui/media/colmap_app.png"
BASE_PATH=$(dirname "$BINARY_PATH")
APP_PATH="$BASE_PATH/COLMAP.app"
APP_BINARY="$APP_PATH/Contents/MacOS/colmap"
APP_LAUNCHER="$APP_PATH/Contents/MacOS/colmap_gui.sh"
ARCHIVE_PATH="$BASE_PATH/COLMAP-mac.zip"

rm -rf "$APP_PATH" "$ARCHIVE_PATH"

echo "Creating bundle directory"
mkdir -p "$APP_PATH/Contents/MacOS" "$APP_PATH/Contents/Resources"

echo "Creating app icon"
icon_tmp=$(mktemp -d)
trap 'rm -rf "$icon_tmp"' EXIT
iconset="$icon_tmp/COLMAP.iconset"
mkdir -p "$iconset"
for size in 16 32 128 256 512; do
    sips -z "$size" "$size" "$ICON_SOURCE" --out "$iconset/icon_${size}x${size}.png" >/dev/null
    double_size=$((size * 2))
    sips -z "$double_size" "$double_size" "$ICON_SOURCE" --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$APP_PATH/Contents/Resources/COLMAP.icns"

echo "Copying binary"
cp "$BINARY_PATH" "$APP_BINARY"

echo "Writing Info.plist"
cat <<EOM >"$APP_PATH/Contents/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple Computer//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleExecutable</key>
    <string>colmap</string>
    <key>CFBundleIdentifier</key>
    <string>COLMAP</string>
    <key>CFBundleName</key>
    <string>COLMAP</string>
    <key>CFBundleDisplayName</key>
    <string>COLMAP</string>
    <key>CFBundleIconFile</key>
    <string>COLMAP.icns</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppSleepDisabled</key>
    <true/>
</dict>
</plist>
EOM

echo "Linking dynamic libraries"
# Homebrew also offers Qt as split formulae (qtbase, qtsvg, etc.). Allow an
# explicit tool path for builds that use a different Qt installation.
if [[ -n ${MACDEPLOYQT:-} ]]; then
    macdeployqt=$MACDEPLOYQT
elif [[ -x "$(brew --prefix qt)/bin/macdeployqt" ]]; then
    macdeployqt="$(brew --prefix qt)/bin/macdeployqt"
else
    macdeployqt="$(brew --prefix qtbase)/bin/macdeployqt"
fi
"$macdeployqt" "$APP_PATH" -no-codesign

echo "Wrapping binary"
cat <<'EOM' >"$APP_LAUNCHER"
#!/bin/bash
script_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$script_path/colmap" gui
EOM
chmod +x "$APP_LAUNCHER"
sed -i '' 's#<string>colmap</string>#<string>colmap_gui.sh</string>#g' "$APP_PATH/Contents/Info.plist"

echo "Signing application binaries"
BREW_PREFIX=$(brew --prefix)
remove_homebrew_rpaths() {
    local binary_path=$1
    while IFS= read -r rpath; do
        if [[ $rpath == "$BREW_PREFIX/"* ]]; then
            install_name_tool -delete_rpath "$rpath" "$binary_path"
        fi
    done < <(otool -l "$binary_path" | awk '/LC_RPATH/{getline; getline; print $2}')
}

adhoc_sign() {
    local path=$1
    # Strip any existing signature first. Some bundled libraries (e.g., the
    # prebuilt onnxruntime dylib) carry a third-party Developer ID signature
    # that was invalidated by macdeployqt/install_name_tool and that older
    # codesign versions fail to replace in place.
    codesign --remove-signature "$path" >/dev/null 2>&1 || true
    if ! codesign --force --sign - "$path" >/dev/null; then
        echo "ERROR: Failed to sign $path" >&2
        return 1
    fi
}

while IFS= read -r file_path; do
    if file "$file_path" | grep -q "Mach-O"; then
        remove_homebrew_rpaths "$file_path"
        adhoc_sign "$file_path"
    fi
done < <(find "$APP_PATH/Contents/Frameworks" "$APP_PATH/Contents/PlugIns" -type f)
remove_homebrew_rpaths "$APP_BINARY"
adhoc_sign "$APP_BINARY"
codesign --force --sign - "$APP_PATH" >/dev/null

echo "Checking packaged binary"
"$APP_BINARY" help >/dev/null
codesign --verify --deep --strict "$APP_PATH"

echo "Compressing application"
ditto -c -k --sequesterRsrc --keepParent "$APP_PATH" "$ARCHIVE_PATH"
