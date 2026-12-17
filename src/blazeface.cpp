#include "blazeface.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

constexpr int32_t kInput = 128;
constexpr int32_t kAnchors = 896;
constexpr int kKeypoints = 6;
constexpr int kRegStride = 4 + kKeypoints * 2;

constexpr const char *kNames[kKeypoints] = {
    "left_eye", "right_eye", "nose", "mouth", "left_ear", "right_ear"};

struct Box {
    float x1, y1, x2, y2;
};

float boxIou(const Box &a, const Box &b) {
    const float x0 = std::max(a.x1, b.x1);
    const float y0 = std::max(a.y1, b.y1);
    const float x1 = std::min(a.x2, b.x2);
    const float y1 = std::min(a.y2, b.y2);
    if (x1 <= x0 || y1 <= y0) return 0.0f;
    const float inter = (x1 - x0) * (y1 - y0);
    const float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / (areaA + areaB - inter);
}

bool duplicates(const Box &candidate, const Box &better, float iouThreshold) {
    if (boxIou(candidate, better) > iouThreshold) return true;
    const float limit =
        0.8f * std::max(better.x2 - better.x1, better.y2 - better.y1);
    const float dx = (candidate.x1 + candidate.x2) * 0.5f -
                     (better.x1 + better.x2) * 0.5f;
    const float dy = (candidate.y1 + candidate.y2) * 0.5f -
                     (better.y1 + better.y2) * 0.5f;
    return dx * dx + dy * dy < limit * limit;
}

// 16x16 grid with two anchors per cell (512), then a single 8x8 grid with six
// anchors per cell (384); fixed-size anchors share the cell centre.
std::vector<QuadPoint> anchorCenters() {
    std::vector<QuadPoint> centers;
    centers.reserve(kAnchors);
    const auto append = [&](int32_t grid, int32_t anchorsPerCell) {
        const float step = static_cast<float>(kInput) / static_cast<float>(grid);
        for (int32_t y = 0; y < grid; ++y) {
            for (int32_t x = 0; x < grid; ++x) {
                const float cx = (static_cast<float>(x) + 0.5f) * step;
                const float cy = (static_cast<float>(y) + 0.5f) * step;
                for (int32_t a = 0; a < anchorsPerCell; ++a) {
                    centers.push_back({cx, cy});
                }
            }
        }
    };
    append(16, 2);
    append(8, 6);
    return centers;
}

void layout(const std::vector<int64_t> &shape, int64_t &anchors, int64_t &stride) {
    if (shape.size() == 3 && shape[0] == 1) {
        anchors = shape[1];
        stride = shape[2];
    } else if (shape.size() == 2) {
        anchors = shape[0];
        stride = shape[1];
    } else {
        throw DecodeError("blazeface: head must be [1, N, K] or [N, K]");
    }
}

}  // namespace

std::vector<FaceDetection> detectBlazeFace(
    const float *reg, const std::vector<int64_t> &regShape,
    const float *cls, const std::vector<int64_t> &clsShape,
    const LetterboxGeo &geo, const BlazeFaceOptions &opts) {
    if (reg == nullptr || cls == nullptr) return {};
    if (!(opts.scoreThreshold >= 0.0f && opts.scoreThreshold <= 1.0f) ||
        !std::isfinite(opts.scoreThreshold)) {
        throw DecodeError("blazeface: scoreThreshold must be finite within 0..1");
    }
    if (!(opts.iouThreshold >= 0.0f && opts.iouThreshold <= 1.0f) ||
        !std::isfinite(opts.iouThreshold)) {
        throw DecodeError("blazeface: iouThreshold must be finite within 0..1");
    }
    if (opts.maxDetections <= 0) {
        throw DecodeError("blazeface: maxDetections must be positive");
    }

    int64_t regAnchors = 0, regStride = 0;
    layout(regShape, regAnchors, regStride);
    if (regAnchors != kAnchors || regStride != kRegStride) {
        throw DecodeError("blazeface: expected [1, 896, 16] regressors");
    }
    int64_t clsAnchors = 0, clsStride = 0;
    layout(clsShape, clsAnchors, clsStride);
    if (clsAnchors != kAnchors || clsStride != 1) {
        throw DecodeError("blazeface: expected [1, 896, 1] classifiers");
    }

    const std::vector<QuadPoint> anchors = anchorCenters();

    float scoreMax = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < kAnchors; ++i) {
        const float raw = cls[i];
        if (std::isfinite(raw) && raw > scoreMax) scoreMax = raw;
    }
    const bool headHoldsLogits = scoreMax > 1.0f;

    std::vector<FaceDetection> candidates;
    for (int32_t i = 0; i < kAnchors; ++i) {
        const float rawScore = cls[i];
        const float score = headHoldsLogits
                                ? 1.0f / (1.0f + std::exp(-rawScore))
                                : rawScore;
        if (!std::isfinite(score) || score < opts.scoreThreshold) continue;

        const float *row = reg + static_cast<size_t>(i) * kRegStride;
        const QuadPoint anchor = anchors[i];
        const float xCenter = anchor.x + row[0];
        const float yCenter = anchor.y + row[1];
        const float width = row[2];
        const float height = row[3];
        if (!(width > 0.0f) || !(height > 0.0f)) continue;

        Box box{xCenter - width * 0.5f, yCenter - height * 0.5f,
                xCenter + width * 0.5f, yCenter + height * 0.5f};
        mapModelPoint(geo, box.x1, box.y1);
        mapModelPoint(geo, box.x2, box.y2);
        if (!(box.x2 > box.x1) || !(box.y2 > box.y1)) continue;

        FaceDetection detection;
        detection.score = score;
        detection.x1 = box.x1;
        detection.y1 = box.y1;
        detection.x2 = box.x2;
        detection.y2 = box.y2;
        for (int k = 0; k < kKeypoints; ++k) {
            QuadPoint p{anchor.x + row[4 + k * 2], anchor.y + row[5 + k * 2]};
            mapModelPoint(geo, p.x, p.y);
            detection.keypoints.push_back({p, 1.0f, kNames[k]});
        }
        candidates.push_back(std::move(detection));
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const FaceDetection &a, const FaceDetection &b) {
                  return a.score > b.score;
              });

    std::vector<bool> merged(candidates.size(), false);
    std::vector<FaceDetection> kept;
    kept.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (merged[i]) continue;
        merged[i] = true;
        std::vector<size_t> group{i};
        Box boxI{candidates[i].x1, candidates[i].y1,
                 candidates[i].x2, candidates[i].y2};
        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (merged[j]) continue;
            Box boxJ{candidates[j].x1, candidates[j].y1,
                     candidates[j].x2, candidates[j].y2};
            if (duplicates(boxJ, boxI, opts.iouThreshold)) {
                merged[j] = true;
                group.push_back(j);
            }
        }
        FaceDetection mergedDet = candidates[i];
        if (group.size() > 1) {
            float weight = 0.0f;
            for (size_t idx : group) weight += candidates[idx].score;
            if (weight > 0.0f) {
                float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;
                const size_t kp = mergedDet.keypoints.size();
                std::vector<QuadPoint> points(kp, QuadPoint{0, 0});
                for (size_t idx : group) {
                    const FaceDetection &m = candidates[idx];
                    x1 += m.x1 * m.score;
                    y1 += m.y1 * m.score;
                    x2 += m.x2 * m.score;
                    y2 += m.y2 * m.score;
                    for (size_t k = 0; k < kp && k < m.keypoints.size(); ++k) {
                        points[k].x += m.keypoints[k].point.x * m.score;
                        points[k].y += m.keypoints[k].point.y * m.score;
                    }
                }
                mergedDet.x1 = x1 / weight;
                mergedDet.y1 = y1 / weight;
                mergedDet.x2 = x2 / weight;
                mergedDet.y2 = y2 / weight;
                for (size_t k = 0; k < kp; ++k) {
                    mergedDet.keypoints[k].point = {points[k].x / weight,
                                                    points[k].y / weight};
                }
            }
        }
        kept.push_back(std::move(mergedDet));
        if (static_cast<int32_t>(kept.size()) >= opts.maxDetections) break;
    }
    return kept;
}

}  // namespace ortv
