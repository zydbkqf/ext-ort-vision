#include "segmentation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

constexpr int32_t kCoefficients = 32;

struct Candidate {
    int32_t classId = -1;
    float score = 0.0f;
    float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;
    int64_t anchor = 0;
};

float boxIou(const Candidate &a, const Candidate &b) {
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

}  // namespace

std::vector<Segmentation> segmentYolo(
    const float *predictions, const std::vector<int64_t> &predShape,
    const float *prototypes, const std::vector<int64_t> &protoShape,
    const LetterboxGeo &geo, const SegmentationOptions &opts) {
    if (predictions == nullptr || prototypes == nullptr) return {};
    if (!std::isfinite(opts.scoreThreshold) || opts.scoreThreshold < 0.0f ||
        opts.scoreThreshold > 1.0f) {
        throw DecodeError("segment: scoreThreshold must be finite within 0..1");
    }
    if (!std::isfinite(opts.iouThreshold) || opts.iouThreshold < 0.0f ||
        opts.iouThreshold > 1.0f) {
        throw DecodeError("segment: iouThreshold must be finite within 0..1");
    }
    if (!std::isfinite(opts.maskThreshold) || opts.maskThreshold < 0.0f ||
        opts.maskThreshold > 1.0f) {
        throw DecodeError("segment: maskThreshold must be finite within 0..1");
    }
    if (opts.maxDetections <= 0 || opts.maxMaskExtent <= 0) {
        throw DecodeError("segment: maxDetections and maxMaskExtent must be positive");
    }

    if (predShape.size() != 3 || predShape[0] != 1) {
        throw DecodeError("segment: predictions must be rank-3 with batch 1");
    }
    if (protoShape.size() != 4 || protoShape[0] != 1) {
        throw DecodeError("segment: prototypes must be [1, C, H, W] or [1, H, W, C]");
    }

    const int64_t first = predShape[1];
    const int64_t second = predShape[2];
    if (first == second) {
        throw DecodeError("segment: both prediction axes are equal, layout ambiguous");
    }
    const int64_t minimumChannels = 4 + kCoefficients + 1;
    int64_t channels = 0, anchors = 0;
    bool channelFirst = false;
    if (second < minimumChannels) {
        channels = first;
        anchors = second;
        channelFirst = true;
    } else if (first < minimumChannels) {
        channels = second;
        anchors = first;
        channelFirst = false;
    } else {
        channels = std::min(first, second);
        anchors = std::max(first, second);
        channelFirst = first < second;
    }
    if (channels < minimumChannels) {
        throw DecodeError("segment: predictions carry fewer than one class plus 32 coefficients");
    }
    const int64_t classes = channels - 4 - kCoefficients;

    const auto valueAt = [&](int64_t channel, int64_t anchor) -> float {
        return channelFirst
                   ? predictions[static_cast<size_t>(channel) * static_cast<size_t>(anchors) +
                                 static_cast<size_t>(anchor)]
                   : predictions[static_cast<size_t>(anchor) * static_cast<size_t>(channels) +
                                 static_cast<size_t>(channel)];
    };

    std::vector<Candidate> candidates;
    for (int64_t anchor = 0; anchor < anchors; ++anchor) {
        int64_t bestClass = -1;
        float bestScore = std::numeric_limits<float>::lowest();
        for (int64_t c = 0; c < classes; ++c) {
            const float score = valueAt(4 + c, anchor);
            if (!std::isfinite(score)) {
                throw DecodeError("segment: predictions carry a non-finite class score");
            }
            if (score > bestScore) {
                bestScore = score;
                bestClass = c;
            }
        }
        if (bestClass < 0 || bestScore < opts.scoreThreshold) continue;

        const float cx = valueAt(0, anchor);
        const float cy = valueAt(1, anchor);
        const float w = valueAt(2, anchor);
        const float h = valueAt(3, anchor);
        if (!std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(w) || !std::isfinite(h)) {
            throw DecodeError("segment: predictions carry a non-finite box");
        }

        float x1 = cx - w * 0.5f;
        float y1 = cy - h * 0.5f;
        float x2 = cx + w * 0.5f;
        float y2 = cy + h * 0.5f;
        mapModelPoint(geo, x1, y1);
        mapModelPoint(geo, x2, y2);
        if (!(x2 > x1) || !(y2 > y1)) continue;
        candidates.push_back({static_cast<int32_t>(bestClass), bestScore,
                              x1, y1, x2, y2, anchor});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate &a, const Candidate &b) { return a.score > b.score; });

    std::vector<Candidate> kept;
    for (const Candidate &candidate : candidates) {
        bool suppressed = false;
        for (const Candidate &other : kept) {
            if (other.classId == candidate.classId &&
                boxIou(candidate, other) > opts.iouThreshold) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) kept.push_back(candidate);
        if (static_cast<int32_t>(kept.size()) >= opts.maxDetections) break;
    }

    const int32_t channelAxis = protoShape[1] == kCoefficients ? 1
                                : protoShape[3] == kCoefficients ? 3 : -1;
    if (channelAxis < 0) {
        throw DecodeError("segment: prototype tensor does not carry 32 channels");
    }
    const int32_t protoHeight = static_cast<int32_t>(
        protoShape[channelAxis == 1 ? 2 : 1]);
    const int32_t protoWidth = static_cast<int32_t>(
        protoShape[channelAxis == 1 ? 3 : 2]);
    if (protoHeight <= 0 || protoWidth <= 0) {
        throw DecodeError("segment: prototype grid is empty");
    }
    const auto protoAt = [&](int32_t coefficient, int32_t y, int32_t x) -> float {
        const size_t index =
            channelAxis == 1
                ? (static_cast<size_t>(coefficient) * protoHeight + y) * protoWidth + x
                : (static_cast<size_t>(y) * protoWidth + x) * kCoefficients +
                      static_cast<size_t>(coefficient);
        return prototypes[index];
    };

    const float inputW = static_cast<float>(geo.dstW);
    const float inputH = static_cast<float>(geo.dstH);
    std::vector<Segmentation> result;
    result.reserve(kept.size());

    for (const Candidate &candidate : kept) {
        Segmentation seg;
        seg.classId = candidate.classId;
        seg.score = candidate.score;
        seg.x1 = candidate.x1;
        seg.y1 = candidate.y1;
        seg.x2 = candidate.x2;
        seg.y2 = candidate.y2;

        const float boxWidth = candidate.x2 - candidate.x1;
        const float boxHeight = candidate.y2 - candidate.y1;
        seg.width = std::clamp(
            static_cast<int32_t>(std::ceil(boxWidth)), 1, opts.maxMaskExtent);
        seg.height = std::clamp(
            static_cast<int32_t>(std::ceil(boxHeight)), 1, opts.maxMaskExtent);
        seg.mask.resize(static_cast<size_t>(seg.width) *
                        static_cast<size_t>(seg.height), 0);

        std::vector<float> probability(static_cast<size_t>(protoWidth) * protoHeight, 0.0f);
        for (int32_t y = 0; y < protoHeight; ++y) {
            for (int32_t x = 0; x < protoWidth; ++x) {
                float logit = 0.0f;
                for (int32_t c = 0; c < kCoefficients; ++c) {
                    logit += valueAt(4 + classes + c, candidate.anchor) *
                             protoAt(c, y, x);
                }
                probability[static_cast<size_t>(y) * protoWidth + x] =
                    1.0f / (1.0f + std::exp(-logit));
            }
        }

        for (int32_t y = 0; y < seg.height; ++y) {
            const float sy = candidate.y1 +
                             (static_cast<float>(y) + 0.5f) * boxHeight /
                                 static_cast<float>(seg.height);
            for (int32_t x = 0; x < seg.width; ++x) {
                const float sx = candidate.x1 +
                                 (static_cast<float>(x) + 0.5f) * boxWidth /
                                     static_cast<float>(seg.width);
                float mx = sx;
                float my = sy;
                mapSourcePoint(geo, mx, my);
                if (mx < 0.0f || my < 0.0f || mx > inputW || my > inputH) continue;

                const float protoX = std::clamp(
                    mx / inputW * protoWidth - 0.5f, 0.0f,
                    static_cast<float>(protoWidth - 1));
                const float protoY = std::clamp(
                    my / inputH * protoHeight - 0.5f, 0.0f,
                    static_cast<float>(protoHeight - 1));
                const int32_t x0 = std::clamp(
                    static_cast<int32_t>(std::floor(protoX)), 0, protoWidth - 1);
                const int32_t y0 = std::clamp(
                    static_cast<int32_t>(std::floor(protoY)), 0, protoHeight - 1);
                const int32_t x1 = std::min(x0 + 1, protoWidth - 1);
                const int32_t y1 = std::min(y0 + 1, protoHeight - 1);
                const float fx = protoX - static_cast<float>(x0);
                const float fy = protoY - static_cast<float>(y0);
                const float top =
                    probability[static_cast<size_t>(y0) * protoWidth + x0] * (1.0f - fx) +
                    probability[static_cast<size_t>(y0) * protoWidth + x1] * fx;
                const float bottom =
                    probability[static_cast<size_t>(y1) * protoWidth + x0] * (1.0f - fx) +
                    probability[static_cast<size_t>(y1) * protoWidth + x1] * fx;
                const float value = top * (1.0f - fy) + bottom * fy;
                seg.mask[static_cast<size_t>(y) * seg.width + x] =
                    value >= opts.maskThreshold ? 255 : 0;
            }
        }
        result.push_back(std::move(seg));
    }
    return result;
}

}  // namespace ortv
