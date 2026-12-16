/*
 * YOLO detection postprocess: decode the raw model head into source-image
 * boxes, run class-aware NMS, and map coordinates back through the letterbox
 * geometry.  This module is pure C++ over plain arrays; it does not touch
 * Zend objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_DETECTION_H
#define PHP_ORT_VISION_DETECTION_H

#include <cstdint>
#include <string>
#include <vector>

#include "preprocess.h"

namespace ortv {

struct Detection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int32_t classId = 0;
    std::string className;
};

struct DetectionResult {
    int32_t imageW = 0;
    int32_t imageH = 0;
    int32_t modelW = 0;
    int32_t modelH = 0;
    std::vector<Detection> detections;
};

/*
 * v1 YOLO export contract this adapter accepts; other input/output layouts
 * are rejected rather than inferred.  The input is 1 x 3 x H x W float32
 * NCHW; the first output is 1 x (4 + numClasses) x anchors float32, channel
 * first, box cxcywh in model pixels, the class branch already sigmoid-activated
 * inside the exported graph, and NMS runs here.
 */
struct YoloModelSpec {
    int32_t inputChannels = 3;
    int32_t outputRank = 3;
    int32_t outputBatch = 1;
    const char *boxFormat = "cxcywh";
    bool scoreSigmoidInGraph = true;
    bool internalNms = true;
};

/*
 * Decode a YOLO head with shape [1, 4 + numClasses, anchors], row-major over
 * anchors: element (row, anchor) at head[row * anchors + anchor].  Boxes are
 * cxcywh in model-input pixels.  The class branch is sigmoid-activated inside
 * the exported graph, so class values are probabilities in 0..1 and the best
 * score is taken directly.  Candidates below `confThresh` are dropped; a
 * class-aware NMS keeps boxes above `iouThresh` IoU, capped at `maxDet`.
 * Boxes are mapped back to source-image pixels through `geo` and clamped to the
 * image bounds.
 */
DetectionResult decodeYoloHead(const float *head, size_t anchors,
                              int32_t numClasses, const LetterboxGeo &geo,
                              float confThresh, float iouThresh,
                              int32_t maxDet);

}  // namespace ortv

#endif  // PHP_ORT_VISION_DETECTION_H
