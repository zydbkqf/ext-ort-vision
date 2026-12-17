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

cflags="$(pkg-config --cflags libjpeg libpng zlib 2>/dev/null || true)"
libs="$(pkg-config --libs libjpeg libpng zlib 2>/dev/null || true)"

# Zend-free adapters and the preprocessing resampler; no GD/core/bridge sources.
# webp_decoder.cpp / gif_decoder.cpp / avif_decoder.cpp are compiled without their
# HAVE_* defines here, so they link the stubs that report unavailable; the stress
# harness feeds only JPEG/PNG fixtures.
sources="src/decoder.cpp src/image_buffer.cpp src/jpeg_decoder.cpp \
src/png_decoder.cpp src/webp_decoder.cpp src/gif_decoder.cpp src/avif_decoder.cpp \
src/exif_orientation.cpp src/preprocess.cpp src/recognition.cpp src/db_detection.cpp src/warp.cpp src/classify.cpp \
src/document.cpp src/blazeface.cpp src/movenet.cpp src/segmentation.cpp src/embedding.cpp src/face_align.cpp"

"$cxx" -std=c++17 -g -O1 -fno-omit-frame-pointer \
    -fsanitize=address,undefined -fno-common \
    -DORTV_TEST_JPEG_FAULT \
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
