/*
 * YOLO detection postprocess: decode the raw model head into source-image
 * boxes, run class-aware NMS (raw heads only), and map coordinates back
 * through the letterbox geometry.  This module is pure C++ over plain arrays;
 * it does not touch Zend objects or ORT handles.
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

struct YoloDecodeOptions {
    float confThresh = 0.25f;
    float iouThresh = 0.45f;
    int32_t maxDet = 300;

    /* Expected number of detection classes for a raw head.  When > 0 the
     * channel axis is pinned to the dimension equal to classes + 4, which
     * removes the need to guess the layout from axis sizes.  0 leaves the
     * layout to the smaller-axis heuristic. */
    int32_t expectedClasses = 0;

    /* True for a NMS-free / end-to-end head such as YOLOv10 emitting
     * [1, N, 6] rows of (x0, y0, x1, y1, score, classId).  Such rows are
     * kept as final detections: sorted by score and capped, but never
     * suppressed a second time.  False for the raw v8/v11 head. */
    bool endToEnd = false;
};

/*
 * Decode the first output of a YOLO model.  `dimA`/`dimB` are the two rank-3
 * output axes after the batch axis (shape [1, dimA, dimB]).
 *
 * Raw head (endToEnd = false) accepts either channel-first
 * [1, 4 + numClasses, anchors] (Ultralytics default) or a candidate-first
 * [1, anchors, 4 + numClasses] transposed export.  The smaller axis is the
 * channel axis; equal axes are rejected rather than guessed at.  Boxes are
 * cxcywh in model-input pixels, the class branch is sigmoid-activated inside
 * the graph, and class-aware NMS runs here.
 *
 * End-to-end head (endToEnd = true) requires [1, N, 6]: xyxy boxes in model
 * space plus score and classId, already final detections.
 *
 * Candidates below `confThresh` are dropped; boxes are mapped back to source
 * pixels through `geo` and clamped to the image bounds.  Throws DecodeError on
 * an unrecognized layout.
 */
DetectionResult decodeYoloHead(const float *head, int64_t dimA, int64_t dimB,
                               const YoloDecodeOptions &opts,
                               const LetterboxGeo &geo);

}  // namespace ortv

#endif  // PHP_ORT_VISION_DETECTION_H
