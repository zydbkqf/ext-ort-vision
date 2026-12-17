#include "classify.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "vision_error.h"

namespace ortv {

Classification classifyTop(const float *head, int64_t count,
                          const std::vector<std::string> &labels,
                          const ClassifyOptions &opts) {
    if (count <= 0) {
        throw DecodeError("classifier output has an empty axis");
    }
    if (labels.empty()) {
        throw DecodeError("classifier label table is empty");
    }
    if (static_cast<size_t>(count) != labels.size()) {
        throw DecodeError("classifier scores/labels count mismatch");
    }

    std::vector<float> scores(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(head[i])) {
            throw DecodeError("classifier output carries a non-finite score");
        }
        scores[static_cast<size_t>(i)] = head[i];
    }

    if (opts.softmax) {
        const float maxValue = *std::max_element(scores.begin(), scores.end());
        float total = 0.0f;
        for (float &value : scores) {
            value = std::exp(value - maxValue);
            total += value;
        }
        if (!(total > 0.0f) || !std::isfinite(total)) {
            throw DecodeError("classifier softmax produced a non-finite total");
        }
        for (float &value : scores) {
            value /= total;
        }
    }

    Classification top;
    top.index = 0;
    top.score = scores[0];
    for (int64_t i = 1; i < count; ++i) {
        const float value = scores[static_cast<size_t>(i)];
        if (value > top.score ||
            (value == top.score && i < static_cast<int64_t>(top.index))) {
            top.index = static_cast<int32_t>(i);
            top.score = value;
        }
    }
    return top;
}

}  // namespace ortv
