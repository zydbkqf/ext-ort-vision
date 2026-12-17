#include "recognition.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "vision_error.h"

namespace ortv {

namespace {

float softmaxMax(const float *row, int64_t count, int32_t &best) {
    float maxValue = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(row[i])) {
            throw DecodeError("recognition output contains a non-finite value");
        }
        if (row[i] > maxValue) {
            maxValue = row[i];
            best = static_cast<int32_t>(i);
        }
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < count; ++i) {
        sum += std::exp(row[i] - maxValue);
    }
    return sum > 0.0f ? 1.0f / sum : 0.0f;
}

}  // namespace

Recognition decodeCtc(const float *head, int64_t steps, int64_t classes,
                      const std::vector<std::string> &charset,
                      const CtcOptions &opts) {
    if (head == nullptr || steps <= 0 || classes <= 0) {
        throw DecodeError("recognition output has an empty time or class axis");
    }
    const int64_t dictSize = static_cast<int64_t>(charset.size());
    // PaddleOCR / RapidOCR lay the virtual list out as
    // [blank, ...charset, " "] (classes = dict + 2); a plain CRNN uses
    // [blank, ...charset] (classes = dict + 1).  The trailing space class
    // occupies the last index only under the former layout.
    const bool trailingSpace = (classes == dictSize + 2);
    const bool plainLayout = (classes == dictSize + 1);
    if (!trailingSpace && !plainLayout) {
        throw DecodeError("recognition output has " + std::to_string(classes) +
                          " classes but the charset has " +
                          std::to_string(dictSize) +
                          " entries; expected charset.size()+1 (one blank) "
                          "or +2 (blank plus a trailing space)");
    }
    if (opts.blankIndex < 0 || opts.blankIndex >= classes) {
        throw DecodeError("blankIndex is outside the recognition output's "
                          "class range");
    }
    const int64_t spaceIndex = trailingSpace ? classes - 1 : -1;

    std::string text;
    double confidenceSum = 0.0;
    int32_t kept = 0;
    int32_t previous = -1;

    for (int64_t t = 0; t < steps; ++t) {
        const float *row = head + t * classes;
        int32_t best = -1;
        float bestValue = -std::numeric_limits<float>::infinity();
        for (int64_t c = 0; c < classes; ++c) {
            if (!std::isfinite(row[c])) {
                throw DecodeError(
                    "recognition output contains a non-finite value");
            }
            if (row[c] > bestValue) {
                bestValue = row[c];
                best = static_cast<int32_t>(c);
            }
        }

        float probability = bestValue;
        if (opts.softmax) {
            probability = softmaxMax(row, classes, best);
        }

        const bool repeated = best == previous;
        previous = best;
        if (repeated || best == opts.blankIndex) {
            continue;
        }

        if (best == spaceIndex) {
            text += ' ';
            confidenceSum += probability;
            ++kept;
            continue;
        }
        const int32_t mapped = best > opts.blankIndex ? best - 1 : best;
        if (mapped < 0 || mapped >= static_cast<int32_t>(dictSize)) {
            throw DecodeError("recognition output class " + std::to_string(best) +
                              " has no charset entry");
        }
        text += charset[static_cast<size_t>(mapped)];
        confidenceSum += probability;
        ++kept;
    }

    Recognition result;
    result.text = std::move(text);
    result.score = kept > 0 ? static_cast<float>(confidenceSum / kept) : 0.0f;
    return result;
}

}  // namespace ortv
