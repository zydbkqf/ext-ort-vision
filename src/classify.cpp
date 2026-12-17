#include "classify.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

std::vector<float> scoreHead(const float *head, int64_t count,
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
    return scores;
}

}  // namespace

std::vector<Classification> classifyTopK(const float *head, int64_t count,
                                        const std::vector<std::string> &labels,
                                        const ClassifyOptions &opts) {
    const std::vector<float> scores = scoreHead(head, count, labels, opts);

    std::vector<int32_t> order(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        order[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });

    int32_t topK = opts.topK;
    if (topK < 1) topK = 1;
    if (topK > count) topK = static_cast<int32_t>(count);

    std::vector<Classification> result;
    result.reserve(static_cast<size_t>(topK));
    for (int32_t k = 0; k < topK; ++k) {
        const int32_t index = order[static_cast<size_t>(k)];
        Classification c;
        c.index = index;
        c.score = scores[static_cast<size_t>(index)];
        result.push_back(c);
    }
    return result;
}

Classification classifyTop(const float *head, int64_t count,
                          const std::vector<std::string> &labels,
                          const ClassifyOptions &opts) {
    ClassifyOptions one = opts;
    one.topK = 1;
    return classifyTopK(head, count, labels, one).front();
}

}  // namespace ortv
