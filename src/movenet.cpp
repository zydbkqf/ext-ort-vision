#include "movenet.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

constexpr int kKeypoints = 17;

constexpr const char *kNames[kKeypoints] = {
    "nose",           "left_eye",       "right_eye",      "left_ear",
    "right_ear",      "left_shoulder",  "right_shoulder", "left_elbow",
    "right_elbow",    "left_wrist",     "right_wrist",    "left_hip",
    "right_hip",      "left_knee",      "right_knee",     "left_ankle",
    "right_ankle"};

}  // namespace

std::vector<PoseDetection> detectMoveNet(
    const float *head, const std::vector<int64_t> &shape,
    const LetterboxGeo &geo, const MoveNetOptions &opts) {
    if (head == nullptr) return {};
    if (!std::isfinite(opts.keypointThreshold) ||
        opts.keypointThreshold < 0.0f || opts.keypointThreshold > 1.0f) {
        throw DecodeError("movenet: keypointThreshold must be finite within 0..1");
    }
    if (!std::isfinite(opts.personThreshold) ||
        opts.personThreshold < 0.0f || opts.personThreshold > 1.0f) {
        throw DecodeError("movenet: personThreshold must be finite within 0..1");
    }

    const bool four = shape.size() == 4 && shape[0] == 1 && shape[1] == 1;
    const bool three = shape.size() == 3 && shape[0] == 1;
    if (!four && !three) {
        throw DecodeError("movenet: expected [1,1,17,3] or [1,17,3]");
    }
    const int64_t points = shape[shape.size() - 2];
    const int64_t stride = shape[shape.size() - 1];
    if (points != kKeypoints || stride < 3) {
        throw DecodeError("movenet: expected 17 keypoints with at least 3 values");
    }

    const float modelW = static_cast<float>(geo.dstW);
    const float modelH = static_cast<float>(geo.dstH);

    PoseDetection person;
    std::vector<PoseKeypoint> joints;
    joints.reserve(kKeypoints);
    float scoreSum = 0.0f;
    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    int32_t visible = 0;

    for (int i = 0; i < kKeypoints; ++i) {
        const float *row = head + static_cast<size_t>(i) * static_cast<size_t>(stride);
        const float y = row[0];
        const float x = row[1];
        const float score = row[2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(score)) {
            throw DecodeError("movenet: output carries a non-finite value");
        }
        QuadPoint p{opts.normalized ? x * modelW : x,
                    opts.normalized ? y * modelH : y};
        mapModelPoint(geo, p.x, p.y);
        joints.push_back({p, score, kNames[i]});
        scoreSum += std::clamp(score, 0.0f, 1.0f);
        if (score >= opts.keypointThreshold) {
            minX = std::min(minX, p.x);
            minY = std::min(minY, p.y);
            maxX = std::max(maxX, p.x);
            maxY = std::max(maxY, p.y);
            ++visible;
        }
    }

    const float meanScore = scoreSum / static_cast<float>(kKeypoints);
    if (meanScore < opts.personThreshold || visible < 2) return {};
    if (!(maxX > minX) || !(maxY > minY)) {
        minX -= 1.0f;
        minY -= 1.0f;
        maxX += 1.0f;
        maxY += 1.0f;
    }
    const float maxW = static_cast<float>(geo.srcW);
    const float maxH = static_cast<float>(geo.srcH);
    person.score = meanScore;
    person.x1 = std::clamp(minX, 0.0f, maxW);
    person.y1 = std::clamp(minY, 0.0f, maxH);
    person.x2 = std::clamp(maxX, 0.0f, maxW);
    person.y2 = std::clamp(maxY, 0.0f, maxH);
    person.keypoints = std::move(joints);
    return {person};
}

}  // namespace ortv
