#!/usr/bin/env bash
# Fetch the pinned third-party fixtures the release tarball excludes: the real
# YOLOv11n ONNX model and the ultralytics AGPL bus.jpg sample.  Each download
# is verified against a pinned SHA-256; a mismatch fails the step instead of
# silently swapping in a different model or image.
#
# Existing files whose hash already matches are left in place, so a warm CI
# cache does not re-download.
#
# Usage: bash tests/fetch-model-fixtures.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIX="$ROOT/tests/fixtures"
mkdir -p "$FIX"

fetch() {
    local dest="$1" url="$2" sha="$3"
    local target="$FIX/$dest"

    if [[ -f "$target" ]]; then
        local existing
        existing="$(shasum -a 256 "$target" | awk '{print $1}')"
        if [[ "$existing" == "$sha" ]]; then
            echo "fixture $dest already present ($sha)"
            return 0
        fi
        echo "fixture $dest hash differs; refetching" >&2
        rm -f "$target"
    fi

    local tmp
    tmp="$(mktemp "$FIX/.${dest}.XXXXXX")"
    trap 'rm -f "$tmp"' EXIT
    echo "downloading $dest <- $url"
    curl -fsSL "$url" -o "$tmp"

    local actual
    actual="$(shasum -a 256 "$tmp" | awk '{print $1}')"
    if [[ "$actual" != "$sha" ]]; then
        echo "SHA-256 mismatch for $dest" >&2
        echo "  expected: $sha" >&2
        echo "  actual:   $actual" >&2
        exit 1
    fi

    mv "$tmp" "$target"
    trap - EXIT
    echo "fixture $dest verified ($sha)"
}

# YOLOv11n ONNX (fixed third-party export; graph traced to an in-graph Sigmoid on
# the class branch, cxcywh model-pixel boxes, [1,84,8400] output).
fetch yolo11n.onnx \
    "https://raw.githubusercontent.com/crnono/yolo_detect_qt/main/pt/yolo11n.onnx" \
    "21bc2cd196d217567c913558afa7d76addbdfc286b13285d6b1362f41aa58542"

# ultralytics bus.jpg (AGPL-3.0 sample; not redistributed in the MIT package).
fetch sample-photo.jpg \
    "https://cdn.jsdelivr.net/gh/ultralytics/ultralytics@main/ultralytics/assets/bus.jpg" \
    "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"
