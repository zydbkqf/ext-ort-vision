#!/usr/bin/env bash
# Fetch the pinned third-party fixtures the release tarball excludes: the real
# YOLOv11n ONNX model, the ultralytics AGPL bus.jpg sample, and the PP-OCRv4/
# v5/v6 ONNX weights and dictionaries.  Each download is verified against a
# pinned SHA-256; a mismatch fails the step instead of silently swapping in a
# different model or image.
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
    mkdir -p "$(dirname "$target")"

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
    tmp="$(mktemp "$FIX/.${dest##*/}.XXXXXX")"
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

# RapidOCR / PP-OCRv4·v5·v6 ONNX + dictionaries, pinned to the RapidAI/RapidOCR
# v3.10.0 ModelScope registry (model_key -> SHA256 in default_models.yaml).
# These are local-only audit fixtures; they are not packaged in the MIT tarball.
MS="https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"

# PP-OCRv4 mobile (det 640, cls 196x48, CTC rec 48 height).
fetch ocr-v4/det.onnx \
    "$MS/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx" \
    "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"
fetch ocr-v4/rec.onnx \
    "$MS/onnx/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile.onnx" \
    "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"
fetch ocr-v4/cls.onnx \
    "$MS/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx" \
    "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"
fetch ocr-v4/dict.txt \
    "$MS/paddle/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile/ppocr_keys_v1.txt" \
    "28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7"

# PP-OCRv5 mobile (det 960, cls 80x160).
fetch ocr-v5/det.onnx \
    "$MS/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx" \
    "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae"
fetch ocr-v5/rec.onnx \
    "$MS/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx" \
    "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5"
fetch ocr-v5/cls.onnx \
    "$MS/onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx" \
    "54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7"
fetch ocr-v5/dict.txt \
    "$MS/paddle/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile/ppocrv5_dict.txt" \
    "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"

# PP-OCRv6 tiny (det 480; no angle classifier).
fetch ocr-v6/det.onnx \
    "$MS/onnx/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx" \
    "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5"
fetch ocr-v6/rec.onnx \
    "$MS/onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx" \
    "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b"
fetch ocr-v6/dict.txt \
    "$MS/paddle/PP-OCRv6/rec/PP-OCRv6_rec_tiny/ppocrv6_tiny_dict.txt" \
    "c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd"

# YOLOv11n ONNX (fixed third-party export; graph traced to an in-graph Sigmoid on
# the class branch, cxcywh model-pixel boxes, [1,84,8400] output).
fetch yolo11n.onnx \
    "https://raw.githubusercontent.com/crnono/yolo_detect_qt/main/pt/yolo11n.onnx" \
    "21bc2cd196d217567c913558afa7d76addbdfc286b13285d6b1362f41aa58542"

# ultralytics bus.jpg (AGPL-3.0 sample; not redistributed in the MIT package).
fetch sample-photo.jpg \
    "https://cdn.jsdelivr.net/gh/ultralytics/ultralytics@main/ultralytics/assets/bus.jpg" \
    "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"

# YOLOv8n-seg instance segmentation (third-party ONNX mirror; AGPL-3.0 weights,
# not redistributed in the MIT package). NCHW float [1,3,640,640] -> predictions
# [1,ch,8400] + prototypes [1,32,160,160].
fetch real-backlog/seg_yolov8n-seg.onnx \
    "https://hf-mirror.com/mobilint/YOLOv8n-seg/resolve/main/yolov8n-seg.onnx" \
    "cb1e689c548b3fa019691c9c1762f38a76276981ce75d31f6c5aae396dbff78b"

# MoveNet Lightning single-pose (third-party ONNX mirror; Apache-2.0 weights).
# Input NHWC int32 [1,192,192,3] raw 0..255; model casts/normalizes internally;
# output [1,1,17,3] joint (y, x, score) rows.
fetch real-backlog/pose_movenet_lightning.onnx \
    "https://hf-mirror.com/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx" \
    "1ad4f8d6c2f776a9967db3993c9ca740bc350104f9d37c151dc183fc29a464ad"

# OnnxTR DB MobileNetV3-Large text/region detector (Apache-2.0 weights). NCHW
# float [1,3,1024,1024] -> logits [1,1,1024,1024]; preserve-aspect letterbox,
# zero pad, DocTR mean [0.798,0.785,0.772] / std [0.264,0.2749,0.287].
fetch real-backlog/doc_mask_db_mobilenetv3.onnx \
    "https://github.com/felixdittrich92/OnnxTR/releases/download/v0.2.0/db_mobilenet_v3_large-4987e7bd.onnx" \
    "4987e7bdea372559808bd5add85fda10e179dc639696fb489e59a197a25b4c64"

# MobileNetV2 1.0 224 ImageNet classifier (Apache-2.0 weights). NCHW float
# [1,3,224,224] -> logits [1,1001]; resize shortest_edge 256 + center crop 224,
# /255, normalize mean/std 0.5. config.json carries the 1001 id2label rows.
fetch real-backlog/mobilenetv2.onnx \
    "https://hf-mirror.com/onnx-community/mobilenet_v2_1.0_224/resolve/main/onnx/model.onnx" \
    "a86af476bbfa58ec86cae5f17d3d17d88c3c2b489e8ae2bd7e02421257f14dc2"
fetch real-backlog/mobilenetv2_config.json \
    "https://hf-mirror.com/onnx-community/mobilenet_v2_1.0_224/resolve/main/config.json" \
    "03a616e64c6ddd4c5b83a73eb7b486e5709e5cfedeff49e5acb586c19c527736"
