#include "embedding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <string>

#include "vision_error.h"

namespace ortv {

namespace {

size_t product(const std::vector<int64_t> &shape) {
    size_t total = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) throw DecodeError("embedding head shape axis is empty");
        total *= static_cast<size_t>(dim);
    }
    return total;
}

}  // namespace

std::vector<float> reduceEmbedding(const float *head,
                                  const std::vector<int64_t> &shape,
                                  const EmbeddingOptions &opts) {
    if (head == nullptr || shape.empty()) {
        throw DecodeError("embedding head is empty");
    }

    std::vector<int64_t> sampleShape(shape.begin() + (shape.size() == 1 ? 0 : 1),
                                      shape.end());
    if (sampleShape.empty()) {
        sampleShape.push_back(shape[0]);
    }
    const size_t sampleTotal = product(sampleShape);

    std::vector<float> values;
    switch (opts.pooling) {
        case EmbeddingPooling::None: {
            values.assign(head, head + sampleTotal);
            break;
        }
        case EmbeddingPooling::Mean: {
            if (sampleShape.size() == 1) {
                values.assign(head, head + sampleTotal);
            } else if (sampleShape.size() == 2) {
                const size_t tokens = static_cast<size_t>(sampleShape[0]);
                const size_t channels = static_cast<size_t>(sampleShape[1]);
                values.assign(channels, 0.0f);
                for (size_t token = 0; token < tokens; ++token) {
                    for (size_t c = 0; c < channels; ++c) {
                        values[c] += head[token * channels + c];
                    }
                }
                for (float &v : values) v /= static_cast<float>(tokens);
            } else if (sampleShape.size() == 3) {
                size_t channels, height, width;
                if (opts.nchw) {
                    channels = static_cast<size_t>(sampleShape[0]);
                    height = static_cast<size_t>(sampleShape[1]);
                    width = static_cast<size_t>(sampleShape[2]);
                } else {
                    channels = static_cast<size_t>(sampleShape[2]);
                    height = static_cast<size_t>(sampleShape[0]);
                    width = static_cast<size_t>(sampleShape[1]);
                }
                values.assign(channels, 0.0f);
                for (size_t y = 0; y < height; ++y) {
                    for (size_t x = 0; x < width; ++x) {
                        for (size_t c = 0; c < channels; ++c) {
                            const size_t index = opts.nchw
                                ? c * height * width + y * width + x
                                : (y * width + x) * channels + c;
                            values[c] += head[index];
                        }
                    }
                }
                const float count = static_cast<float>(height * width);
                for (float &v : values) v /= count;
            } else {
                throw DecodeError("embedding mean pooling does not support this rank");
            }
            break;
        }
        case EmbeddingPooling::Cls: {
            if (sampleShape.size() == 1) {
                values.assign(head, head + sampleTotal);
            } else if (sampleShape.size() == 2) {
                const size_t channels = static_cast<size_t>(sampleShape[1]);
                values.assign(head, head + channels);
            } else {
                throw DecodeError("embedding cls pooling expects [N, tokens, channels]");
            }
            break;
        }
    }

    if (values.empty()) {
        throw DecodeError("embedding output has no dimensions");
    }
    if (opts.dimensions > 0 &&
        values.size() != static_cast<size_t>(opts.dimensions)) {
        throw DecodeError("embedding dimension disagrees with configured length");
    }
    for (float v : values) {
        if (!std::isfinite(v)) {
            throw DecodeError("embedding output carries a non-finite value");
        }
    }
    if (opts.normalize) {
        double sum = 0.0;
        for (float v : values) sum += static_cast<double>(v) * v;
        const double norm = std::sqrt(sum);
        if (!(norm > 1e-12)) {
            throw DecodeError("embedding output has zero norm and cannot be normalized");
        }
        for (float &v : values) {
            v = static_cast<float>(static_cast<double>(v) / norm);
        }
    }
    return values;
}

}  // namespace ortv
