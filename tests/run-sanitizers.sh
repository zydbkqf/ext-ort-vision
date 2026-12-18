#!/usr/bin/env bash
# AddressSanitizer / UndefinedSanitizer runner for the native decode and resize
# ownership.  Does not build or load the PHP extension.
#
#   macOS: ASan catches address errors; LeakSanitizer is NOT supported on
#          Darwin ("detect_leaks is not supported on this platform").
#   Linux: ASan includes LSan; detect_leaks=1 is the leak gate.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

cxx="${CXX:-clang++}"
asan_out="/tmp/ort_vision_native_stress_asan"

cflags="$(pkg-config --cflags libjpeg libpng zlib libwebp libavif 2>/dev/null || true)"
libs="$(pkg-config --libs libjpeg libpng zlib libwebp libavif 2>/dev/null || true)"

# giflib historically ships no pkg-config file on some distros; resolve it the
# same way config.m4 does: prefer pkg-config `giflib`, then common prefixes,
# and fall back to the default linker search path.  Avoid hardcoding a
# Homebrew-only path that does not exist on Linux.
gif_cflags=""
gif_libs=""
if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists giflib 2>/dev/null; then
    gif_cflags="$(pkg-config --cflags giflib)"
    gif_libs="$(pkg-config --libs giflib)"
else
    gif_inc_dir=""
    gif_lib_dir=""
    for cand in /usr/include /usr/local/include /opt/homebrew/include /opt/homebrew/opt/giflib/include; do
        if test -f "$cand/gif_lib.h"; then
            gif_inc_dir="$cand"
            break
        fi
    done
    for cand_lib in /usr/lib /usr/lib64 /usr/local/lib /opt/homebrew/lib /opt/homebrew/opt/giflib/lib; do
        if ls "$cand_lib"/libgif.* >/dev/null 2>&1; then
            gif_lib_dir="$cand_lib"
            break
        fi
    done
    test -n "$gif_inc_dir" && gif_cflags="-I$gif_inc_dir"
    if test -n "$gif_lib_dir"; then
        gif_libs="-L$gif_lib_dir -lgif"
    else
        gif_libs="-lgif"
    fi
fi
cflags="$cflags $gif_cflags"
libs="$libs $gif_libs"

# GIF/WebP/AVIF are compiled against their real backend libraries here so the
# harness exercises those parsers under ASan/UBSan too, not just stubs.
decoder_defines="-DHAVE_GIF -DHAVE_WEBP -DHAVE_AVIF"

# Zend-free adapters and the preprocessing resampler; no GD/core/bridge sources.
sources="src/decoder.cpp src/image_buffer.cpp src/jpeg_decoder.cpp \
src/png_decoder.cpp src/webp_decoder.cpp src/gif_decoder.cpp src/avif_decoder.cpp \
src/exif_orientation.cpp src/preprocess.cpp src/recognition.cpp src/db_detection.cpp src/warp.cpp src/classify.cpp \
src/document.cpp src/blazeface.cpp src/movenet.cpp src/segmentation.cpp src/embedding.cpp src/face_align.cpp"

"$cxx" -std=c++17 -g -O1 -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-common \
    -DORTV_TEST_JPEG_FAULT $decoder_defines \
    -Isrc $cflags \
    tests/native_decode_stress.cpp $sources $libs \
    -o "$asan_out"

if [ "$(uname -s)" = "Linux" ]; then
    ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1 \
    "$asan_out" tests/fixtures
    leak_status="LSan enabled"
else
    # LeakSanitizer is unavailable on macOS; still catch OOB/UAF/double-free/UB.
    ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1 \
    "$asan_out" tests/fixtures
    leak_status="ASan/UBSan clean; LSan unsupported on macOS"
fi

echo "sanitizers: $leak_status"
