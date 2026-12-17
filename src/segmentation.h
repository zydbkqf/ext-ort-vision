/*
 * YOLOv8-seg instance segmentation decoder.  Pure C++ over plain arrays; no
 * Zend objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_SEGMENTATION_H
#define PHP_ORT_VISION_SEGMENTATION_H

#include <cstdint>
#include <vector>

#include "preprocess.h"

namespace ortv {

struct Segmentation {
    int32_t classId = -1;
    float score = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    int32_t width = 0;
    int32_t height = 0;
    std::vector<uint8_t> mask;
};

struct SegmentationOptions {
    float scoreThreshold = 0.25f;
    float iouThreshold = 0.45f;
    float maskThreshold = 0.5f;
    int32_t maxDetections = 100;
    int32_t maxMaskExtent = 512;
};

/*
 * Decode a YOLOv8-seg head.  `predictions` is rank-3 batch 1 with
 * [1, 4 + classes + 32, anchors] or the transposed layout; `prototypes` is
 * [1, 32, h, w] or [1, h, w, 32].  Kept instances carry a cropped uint8 mask
 * (255 inside, 0 outside) in source coordinates.  Throws DecodeError on a
 * mismatched prototype layout or non-finite prediction.
 */
std::vector<Segmentation> segmentYolo(
    const float *predictions, const std::vector<int64_t> &predShape,
    const float *prototypes, const std::vector<int64_t> &protoShape,
    const LetterboxGeo &geo, const SegmentationOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_SEGMENTATION_H
