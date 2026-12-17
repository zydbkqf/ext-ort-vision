/*
 * MediaPipe BlazeFace short-range face decoder.  Pure C++ over plain arrays;
 * no Zend objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_BLAZEFACE_H
#define PHP_ORT_VISION_BLAZEFACE_H

#include <cstdint>
#include <string>
#include <vector>

#include "db_detection.h"
#include "preprocess.h"

namespace ortv {

struct FaceKeypoint {
    QuadPoint point;
    float score = 1.0f;
    std::string name;
};

struct FaceDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    std::vector<FaceKeypoint> keypoints;
};

struct BlazeFaceOptions {
    float scoreThreshold = 0.5f;
    float iouThreshold = 0.45f;
    int32_t maxDetections = 100;
};

/*
 * Decode a BlazeFace short-range graph.  `reg` is [1, 896, 16] (box x, y, w, h
 * plus six landmarks) and `cls` is [1, 896, 1]; a head whose maximum exceeds
 * 1 is treated as raw logits and sigmoid-activated.  Boxes and landmarks are
 * mapped through `geo` and clamped to the source extent.  Throws DecodeError on
 * a mismatched anchor count or out-of-range option.
 */
std::vector<FaceDetection> detectBlazeFace(
    const float *reg, const std::vector<int64_t> &regShape,
    const float *cls, const std::vector<int64_t> &clsShape,
    const LetterboxGeo &geo, const BlazeFaceOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_BLAZEFACE_H
