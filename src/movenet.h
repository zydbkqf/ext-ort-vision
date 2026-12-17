/*
 * MoveNet single-person pose decoder.  Pure C++ over plain arrays; no Zend
 * objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_MOVENET_H
#define PHP_ORT_VISION_MOVENET_H

#include <cstdint>
#include <string>
#include <vector>

#include "db_detection.h"
#include "preprocess.h"

namespace ortv {

struct PoseKeypoint {
    QuadPoint point;
    float score = 0.0f;
    std::string name;
};

struct PoseDetection {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    std::vector<PoseKeypoint> keypoints;
};

struct MoveNetOptions {
    bool normalized = true;
    float keypointThreshold = 0.2f;
    float personThreshold = 0.3f;
};

/*
 * Decode a MoveNet head.  Accepted shapes [1,1,17,3] or [1,17,3] with rows
 * of (y, x, score) in model space.  Returns at most one detection whose box
 * bounds the visible joints; an empty vector when mean visibility is below
 * `personThreshold` or fewer than two joints are visible.
 */
std::vector<PoseDetection> detectMoveNet(
    const float *head, const std::vector<int64_t> &shape,
    const LetterboxGeo &geo, const MoveNetOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_MOVENET_H
