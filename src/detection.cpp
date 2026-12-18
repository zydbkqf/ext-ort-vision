#include "detection.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "vision_error.h"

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

Detection mapToSource(float mx1, float my1, float mx2, float my2,
                      const LetterboxGeo &geo) {
    Detection d{};
    if (!std::isfinite(geo.scale) || geo.scale <= 0.0f) {
        return d;
    }
    const float invScale = 1.0f / geo.scale;
    const float maxX = static_cast<float>(geo.srcW);
    const float maxY = static_cast<float>(geo.srcH);
    d.x1 = std::clamp((mx1 - geo.padX) * invScale, 0.0f, maxX);
    d.y1 = std::clamp((my1 - geo.padY) * invScale, 0.0f, maxY);
    d.x2 = std::clamp((mx2 - geo.padX) * invScale, 0.0f, maxX);
    d.y2 = std::clamp((my2 - geo.padY) * invScale, 0.0f, maxY);
    return d;
}

DetectionResult decodeRaw(const float *head, int64_t dimA, int64_t dimB,
                          const YoloDecodeOptions &opts,
                          const LetterboxGeo &geo) {
    DetectionResult res;
    res.imageW = geo.srcW;
    res.imageH = geo.srcH;
    res.modelW = geo.dstW;
    res.modelH = geo.dstH;

    if (geo.scale <= 0.0f) {
        return res;
    }

    int64_t channels = 0;
    int64_t anchors = 0;
    bool channelFirst = true;
    if (opts.expectedClasses > 0) {
        const int64_t expectedCh = opts.expectedClasses + 4;
        if (dimA == expectedCh) {
            channels = dimA;
            anchors = dimB;
        } else if (dimB == expectedCh) {
            channelFirst = false;
            channels = dimB;
            anchors = dimA;
        } else {
            throw DecodeError(
                "YOLO head channel count does not match expected classes");
        }
    } else {
        if (dimA == dimB) {
            throw DecodeError(
                "YOLO head: both output axes are equal, channel axis is "
                "ambiguous");
        }
        channelFirst = dimA < dimB;
        channels = channelFirst ? dimA : dimB;
        anchors = channelFirst ? dimB : dimA;
    }
    if (channels < 5) {
        throw DecodeError("YOLO head channels must be at least 5");
    }
    const int32_t numClasses = static_cast<int32_t>(channels - 4);

    auto at = [&](int64_t channel, int64_t anchor) -> float {
        return channelFirst ? head[channel * anchors + anchor]
                             : head[anchor * channels + channel];
    };

    std::vector<Detection> candidates;
    for (int64_t a = 0; a < anchors; ++a) {
        const float cx = at(0, a);
        const float cy = at(1, a);
        const float w = at(2, a);
        const float h = at(3, a);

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
            const float score = at(4 + c, a);
            if (score > bestScore) {
                bestScore = score;
                bestClass = c;
            }
        }
        if (!std::isfinite(bestScore) || bestScore < opts.confThresh) {
            continue;
        }

        Detection d = mapToSource(cx - w * 0.5f, cy - h * 0.5f,
                                  cx + w * 0.5f, cy + h * 0.5f, geo);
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
            if (boxIou(candidates[i], candidates[j]) > opts.iouThresh) {
                suppressed[j] = true;
            }
        }
    }

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        res.detections.push_back(candidates[i]);
        if (opts.maxDet > 0 &&
            static_cast<int32_t>(res.detections.size()) >= opts.maxDet) {
            break;
        }
    }
    return res;
}

DetectionResult decodeEndToEnd(const float *head, int64_t rows, int64_t width,
                               const YoloDecodeOptions &opts,
                               const LetterboxGeo &geo) {
    DetectionResult res;
    res.imageW = geo.srcW;
    res.imageH = geo.srcH;
    res.modelW = geo.dstW;
    res.modelH = geo.dstH;

    if (width != 6) {
        throw DecodeError("end-to-end YOLO head must be [1, N, 6]");
    }
    if (geo.scale <= 0.0f) {
        return res;
    }

    std::vector<Detection> candidates;
    for (int64_t r = 0; r < rows; ++r) {
        const float x0 = head[r * 6 + 0];
        const float y0 = head[r * 6 + 1];
        const float x1 = head[r * 6 + 2];
        const float y1 = head[r * 6 + 3];
        const float score = head[r * 6 + 4];
        const float classRaw = head[r * 6 + 5];

        if (!std::isfinite(x0) || !std::isfinite(y0) ||
            !std::isfinite(x1) || !std::isfinite(y1) ||
            !std::isfinite(score) || !std::isfinite(classRaw) ||
            score < opts.confThresh || classRaw < 0.0f) {
            continue;
        }
        if (classRaw > static_cast<float>(std::numeric_limits<int32_t>::max())) {
            continue;
        }
        const int32_t classId = static_cast<int32_t>(classRaw);
        if (static_cast<float>(classId) != classRaw) {
            continue;
        }

        Detection d = mapToSource(x0, y0, x1, y1, geo);
        if (d.x2 <= d.x1 || d.y2 <= d.y1) {
            continue;
        }
        d.score = score;
        d.classId = classId;
        candidates.push_back(d);
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Detection &a, const Detection &b) {
                  return a.score > b.score;
              });

    for (const auto &c : candidates) {
        res.detections.push_back(c);
        if (opts.maxDet > 0 &&
            static_cast<int32_t>(res.detections.size()) >= opts.maxDet) {
            break;
        }
    }
    return res;
}

}  // namespace

DetectionResult decodeYoloHead(const float *head, int64_t dimA, int64_t dimB,
                               const YoloDecodeOptions &opts,
                               const LetterboxGeo &geo) {
    if (head == nullptr || dimA <= 0 || dimB <= 0) {
        DetectionResult res;
        res.imageW = geo.srcW;
        res.imageH = geo.srcH;
        res.modelW = geo.dstW;
        res.modelH = geo.dstH;
        return res;
    }
    if (opts.endToEnd) {
        return decodeEndToEnd(head, dimA, dimB, opts, geo);
    }
    return decodeRaw(head, dimA, dimB, opts, geo);
}

}  // namespace ortv
