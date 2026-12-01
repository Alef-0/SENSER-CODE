#!/usr/bin/env bash
# Rebuilds the ESP32-S3 Arduino libraries with a 64 KB data cache and 64-byte lines. It uses the same source
# versions as the installed PlatformIO package, and never changes that package or anything else in ~/.platformio.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STOCK="$HOME/.platformio/packages/framework-arduinoespressif32-esp32s3-libs"
WORK="$(cd "$SCRIPT_DIR/../../.." && pwd)/arduino-libs-64k"
FIRMWARE_LIBS="$SCRIPT_DIR/../arduino-libs-64k/esp32s3-libs"  # Used by platformio.ini.
MIN_FREE_GB=25

# Versions from the stock package's versions.txt.
LIB_BUILDER_SHA=6671d0bd65cdb9d4cc1001b759e8610de945a8d5
IDF_TAG=v5.5.5
IDF_SHA=b774170ff46c393eeb5e495ea37936038d3f4f4f
ARDUINO_SHA=e7c1e8cd47bcaf02da3a00d81b886d057d93c7d9
TINYUSB_SHA=88c7f0b812ad516adc670bf67627911021f0951e
# versions.txt has no camera commit. This was the last one on master before the stock package was built.
CAMERA_SHA=3fb41a99d61a853313d1cd5543ebf2c109ef7c0e
JQ_URL=https://github.com/jqlang/jq/releases/download/jq-1.8.1/jq-linux-amd64
JQ_SHA256=020468de7539ce70ef1bceaf7cde2e8c4f2ca6c3afb84642aabc5c97d9fc2a0d

usage() {
    echo "Usage: $(basename "$0") [--work-dir DIR] [fetch|build|check|install|all]"
    echo "  fetch  download the sources and build tools (several GB)"
    echo "  build  build the libraries, check them, then install them"
    echo "  check  compare the finished package with the stock one"
    echo "  install  copy the finished package from the work folder into firmware/"
    echo "  all    fetch, then build (default)"
    echo "Default work folder: $WORK (no spaces allowed). Finished steps can be rerun."
}

STEP=all
while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir) [ $# -ge 2 ] || { usage; exit 2; }; WORK=$(realpath -m "$2"); shift 2 ;;
        fetch|build|check|install|all) STEP=$1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
done
case "$WORK" in *[[:space:]]*) echo "ESP-IDF cannot build in a folder with spaces: $WORK" >&2; exit 1 ;; esac
[ -f "$STOCK/versions.txt" ] || { echo "Stock package not found: $STOCK (see firmware/instructions.txt)" >&2; exit 1; }

BUILDER="$WORK/lib-builder"
PACKAGE="$BUILDER/out/tools/esp32-arduino-libs/esp32s3"
INSTALLED="$WORK/esp32s3-libs"
export IDF_PATH="$WORK/esp-idf" IDF_TOOLS_PATH="$WORK/idf-tools"
export CCACHE_DIR="$WORK/ccache" IDF_COMPONENT_CACHE_PATH="$WORK/component-cache"
export PATH="$WORK/bin:$PATH"

# ESP-IDF cannot create its Python environment from inside another one, so leave any active one.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    PATH=":$PATH:"
    PATH=${PATH//":$VIRTUAL_ENV/bin:"/:}
    PATH=${PATH#:}
    PATH=${PATH%:}
fi
unset VIRTUAL_ENV PYTHONHOME
hash -r
python3 -c 'import sys; sys.exit(sys.prefix != sys.base_prefix)' ||
    { echo "python3 is from a virtual environment: $(command -v python3). Run 'deactivate' and try again." >&2; exit 1; }

# Uses the system Python, because ESP-IDF's own environment may not include PyYAML.
HOST_PYTHON=$(command -v python3)
"$HOST_PYTHON" -c "import yaml" || { echo "PyYAML is required (python3 -c 'import yaml')" >&2; exit 1; }
check_libs() { env -u PYTHONPATH -u PYTHONNOUSERSITE -u VIRTUAL_ENV "$HOST_PYTHON" "$SCRIPT_DIR/check_libs.py" "$@"; }

# Downloads one commit without history: fetch_commit URL SHA DIR
fetch_commit() {
    [ "$(git -C "$3" rev-parse --show-toplevel 2>/dev/null)" = "$3" ] || { git init -q "$3"; git -C "$3" remote add origin "$1"; }
    [ "$(git -C "$3" rev-parse -q --verify HEAD || true)" = "$2" ] && return
    echo "* Fetching $1 at ${2:0:10}"
    git -C "$3" fetch -q --depth 1 origin "$2"
    git -C "$3" checkout -q --detach "$2"
}

fetch() {
    mkdir -p "$WORK/bin"
    local free_gb
    free_gb=$(df --output=avail -BG "$WORK" | tail -1 | tr -dc 0-9)
    [ "$free_gb" -ge "$MIN_FREE_GB" ] || { echo "Need $MIN_FREE_GB GB free, found $free_gb GB" >&2; exit 1; }

    fetch_commit https://github.com/espressif/esp32-arduino-lib-builder.git "$LIB_BUILDER_SHA" "$BUILDER"
    fetch_commit https://github.com/espressif/arduino-esp32.git "$ARDUINO_SHA" "$BUILDER/components/arduino"
    fetch_commit https://github.com/hathach/tinyusb.git "$TINYUSB_SHA" "$BUILDER/components/arduino_tinyusb/tinyusb"
    fetch_commit https://github.com/espressif/esp-idf.git "$IDF_SHA" "$IDF_PATH"
    # ESP-IDF reads its version from this tag.
    git -C "$IDF_PATH" fetch -q --depth 1 origin "refs/tags/$IDF_TAG:refs/tags/$IDF_TAG"
    git -C "$IDF_PATH" submodule update --init --recursive --depth 1

    # Same TinyUSB patches as lib-builder's update-components.sh.
    local tinyusb="$BUILDER/components/arduino_tinyusb/tinyusb" patch
    for patch in "$BUILDER"/patches/tinyusb/*.diff; do
        git -C "$tinyusb" apply --reverse --check "$patch" 2>/dev/null || git -C "$tinyusb" apply "$patch"
    done

    "$IDF_PATH/install.sh" esp32s3
    python3 "$IDF_PATH/tools/idf_tools.py" install ninja
    if ! echo "$JQ_SHA256  $WORK/bin/jq" | sha256sum --check --status 2>/dev/null; then
        curl -fsSL "$JQ_URL" -o "$WORK/bin/jq.part"
        echo "$JQ_SHA256  $WORK/bin/jq.part" | sha256sum --check --status || { echo "jq checksum mismatch" >&2; exit 1; }
        mv "$WORK/bin/jq.part" "$WORK/bin/jq"
    fi
    chmod +x "$WORK/bin/jq"
}

# Runs one lib-builder target with a clean configuration: idf_target TARGET CONFIG...
idf_target() {
    local target=$1 name
    local configs="configs/defconfig.common;configs/defconfig.esp32s3;configs/defconfig.debug_default;configs/defconfig.esp_sr"
    shift
    for name in "$@" cache64; do configs="$configs;configs/defconfig.$name"; done
    echo "* $target: $configs"
    rm -rf build sdkconfig
    idf.py -DIDF_TARGET=esp32s3 -DSDKCONFIG_DEFAULTS="$configs" "$target"
}

build() {
    [ -x "$WORK/bin/jq" ] || { echo "Run the fetch step first" >&2; exit 1; }
    cd "$BUILDER"
    set +eu
    # shellcheck disable=SC1091
    source "$IDF_PATH/export.sh"
    set -eu
    command -v idf.py >/dev/null && command -v ninja >/dev/null || { echo "ESP-IDF setup failed" >&2; exit 1; }
    export CHIP_VARIANT=esp32s3 MATTER_LIB_SUFFIX="" IDF_CCACHE_ENABLE=1 IDF_COMPONENT_OVERWRITE_MANAGED_COMPONENTS=1
    printf '%s\n' CONFIG_ESP32S3_DATA_CACHE_64KB=y CONFIG_ESP32S3_DATA_CACHE_LINE_64B=y > configs/defconfig.cache64
    rm -rf out
    mkdir -p "$(dirname "$PACKAGE")"

    # Let ESP-IDF choose the components, pin any that differ from the stock package, then check again.
    git checkout -q -- main/idf_component.yml
    check_libs pin --builder "$BUILDER" --stock "$STOCK" --camera "$CAMERA_SHA"
    rm -f dependencies.lock
    idf_target reconfigure qio 80m qio_ram
    check_libs pin --builder "$BUILDER" --stock "$STOCK" --camera "$CAMERA_SHA"
    rm -f dependencies.lock
    idf_target reconfigure qio 80m qio_ram
    check_libs versions --builder "$BUILDER" --stock "$STOCK"

    # The shared libraries, then the bootloader and memory variant used by qio_opi boards.
    idf_target idf-libs qio 80m qio_ram
    idf_target copy-bootloader qio 80m qio_ram
    idf_target mem-variant qio 80m opi_ram

    check_libs versions --builder "$BUILDER" --stock "$STOCK"
    cp "$STOCK/versions.txt" "$PACKAGE/"
    echo "local: 64 KB data cache, 64-byte lines, esp32-camera $CAMERA_SHA" >> "$PACKAGE/versions.txt"
    # "-dcache64" ranks below the stock version, so only projects that ask for this package will use it.
    sed 's/"version": "\([^"+]*\)"/"version": "\1-dcache64"/' "$STOCK/package.json" > "$PACKAGE/package.json"
    check_libs order --package "$PACKAGE" --stock "$STOCK"
    check

    # Only a package that passed the checks gets this far, so a failed rebuild cannot break the firmware build.
    rm -rf "$INSTALLED.new"
    cp -a "$PACKAGE" "$INSTALLED.new"
    rm -rf "$INSTALLED"
    mv "$INSTALLED.new" "$INSTALLED"
    install_libs
}

# Replaces the firmware's copy of the libraries with the finished package.
install_libs() {
    [ -f "$INSTALLED/package.json" ] || { echo "No finished package in $INSTALLED. Run the build step first." >&2; exit 1; }
    mkdir -p "$(dirname "$FIRMWARE_LIBS")"
    rm -rf "$FIRMWARE_LIBS.new"
    cp -a "$INSTALLED" "$FIRMWARE_LIBS.new"
    rm -rf "$FIRMWARE_LIBS"
    mv "$FIRMWARE_LIBS.new" "$FIRMWARE_LIBS"
    echo "Installed for PlatformIO: $(realpath "$FIRMWARE_LIBS")"
}

check() {
    check_libs package --package "$PACKAGE" --stock "$STOCK"
    echo "Package ready: $PACKAGE"
}

case "$STEP" in
    fetch) fetch ;;
    build) build ;;
    check) check ;;
    install) install_libs ;;
    all) fetch; build ;;
esac
