#include "detection.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ortv {

namespace {

float boxIou(const Detection &a, const Detection &b) {
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0f, x2 - x1);
    const float ih = std::max(0.0f, y2 - y1);
    const float inter = iw * ih;
    const float areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float unionArea = areaA + areaB - inter;
    return unionArea <= 0.0f ? 0.0f : inter / unionArea;
}

}  // namespace

DetectionResult decodeYoloHead(const float *head, size_t anchors,
                              int32_t numClasses, const LetterboxGeo &geo,
                              float confThresh, float iouThresh,
                              int32_t maxDet) {
    DetectionResult res;
    res.imageW = geo.srcW;
    res.imageH = geo.srcH;
    res.modelW = geo.dstW;
    res.modelH = geo.dstH;

    if (head == nullptr || anchors == 0 || numClasses <= 0 || geo.scale <= 0.0f) {
        return res;
    }

    const float invScale = 1.0f / geo.scale;
    /* Half-open interval [0,W) x [0,H): clip to the image edge coordinates,
     * not W-1/H-1, so a mapped box does not lose a last column/row. */
    const float maxX = static_cast<float>(geo.srcW);
    const float maxY = static_cast<float>(geo.srcH);

    std::vector<Detection> candidates;

    for (size_t a = 0; a < anchors; ++a) {
        const float cx = head[0 * anchors + a];
        const float cy = head[1 * anchors + a];
        const float w = head[2 * anchors + a];
        const float h = head[3 * anchors + a];

        /* Drop anchors whose box geometry is non-finite or degenerate instead
         * of letting NaN/Inf reach the clamp and the result set. */
        if (!std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(w) || !std::isfinite(h) ||
            w <= 0.0f || h <= 0.0f) {
            continue;
        }

        float bestScore = std::numeric_limits<float>::lowest();
        int32_t bestClass = 0;
        for (int32_t c = 0; c < numClasses; ++c) {
            const float score = head[(4 + c) * anchors + a];
            if (score > bestScore) {
                bestScore = score;
                bestClass = c;
            }
        }
        if (!std::isfinite(bestScore) || bestScore < confThresh) {
            continue;
        }

        const float mx1 = cx - w * 0.5f;
        const float my1 = cy - h * 0.5f;
        const float mx2 = cx + w * 0.5f;
        const float my2 = cy + h * 0.5f;

        Detection d;
        d.x1 = std::clamp((mx1 - geo.padX) * invScale, 0.0f, maxX);
        d.y1 = std::clamp((my1 - geo.padY) * invScale, 0.0f, maxY);
        d.x2 = std::clamp((mx2 - geo.padX) * invScale, 0.0f, maxX);
        d.y2 = std::clamp((my2 - geo.padY) * invScale, 0.0f, maxY);
        if (d.x2 <= d.x1 || d.y2 <= d.y1) {
            continue;
        }
        d.score = bestScore;
        d.classId = bestClass;
        candidates.push_back(d);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Detection &a, const Detection &b) {
                  return a.score > b.score;
              });

    std::vector<bool> suppressed(candidates.size(), false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j] || candidates[j].classId != candidates[i].classId) {
                continue;
            }
            if (boxIou(candidates[i], candidates[j]) > iouThresh) {
                suppressed[j] = true;
            }
        }
    }

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        res.detections.push_back(candidates[i]);
        if (maxDet > 0 && static_cast<int32_t>(res.detections.size()) >= maxDet) {
            break;
        }
    }
    return res;
}

}  // namespace ortv
