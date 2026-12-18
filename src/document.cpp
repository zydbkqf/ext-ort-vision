#include "document.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

float quadArea(const std::array<QuadPoint, 4> &q) {
    float a = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const QuadPoint &p = q[i];
        const QuadPoint &n = q[(i + 1) % 4];
        a += p.x * n.y - n.x * p.y;
    }
    return 0.5f * std::fabs(a);
}

std::array<QuadPoint, 4> mapQuad(const std::array<QuadPoint, 4> &model,
                                 const LetterboxGeo &geo) {
    std::array<QuadPoint, 4> out{};
    for (int i = 0; i < 4; ++i) {
        out[i] = model[i];
        mapModelPoint(geo, out[i].x, out[i].y);
    }
    return out;
}

DocumentResult toResult(const std::array<QuadPoint, 4> &quad, float score) {
    DocumentResult r;
    r.quad = quad;
    r.score = score;
    r.x1 = std::min({quad[0].x, quad[1].x, quad[2].x, quad[3].x});
    r.y1 = std::min({quad[0].y, quad[1].y, quad[2].y, quad[3].y});
    r.x2 = std::max({quad[0].x, quad[1].x, quad[2].x, quad[3].x});
    r.y2 = std::max({quad[0].y, quad[1].y, quad[2].y, quad[3].y});
    return r;
}

struct Component {
    int32_t count = 0;
    std::vector<QuadPoint> boundary;
};

std::vector<Component> components(const float *data, int32_t width,
                                  int32_t height, float threshold) {
    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> visited(total, 0);
    std::vector<Component> result;
    std::vector<size_t> queue;
    queue.reserve(total / 8 + 1);

    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            const size_t index = static_cast<size_t>(y) * width + x;
            if (visited[index] != 0 || data[index] < threshold) {
                continue;
            }
            Component comp;
            queue.clear();
            queue.push_back(index);
            visited[index] = 1;
            for (size_t head = 0; head < queue.size(); ++head) {
                const size_t cur = queue[head];
                const int32_t cx = static_cast<int32_t>(cur % static_cast<size_t>(width));
                const int32_t cy = static_cast<int32_t>(cur / static_cast<size_t>(width));
                ++comp.count;
                bool onBoundary = false;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int32_t nx = cx + dx;
                        const int32_t ny = cy + dy;
                        if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
                            onBoundary = true;
                            continue;
                        }
                        const size_t neighbor = static_cast<size_t>(ny) * width + nx;
                        if (data[neighbor] < threshold) {
                            if (dx == 0 || dy == 0) onBoundary = true;
                            continue;
                        }
                        if (visited[neighbor] == 0) {
                            visited[neighbor] = 1;
                            queue.push_back(neighbor);
                        }
                    }
                }
                if (onBoundary) {
                    comp.boundary.push_back(
                        {static_cast<float>(cx) + 0.5f,
                         static_cast<float>(cy) + 0.5f});
                }
            }
            if (comp.count > 0) result.push_back(std::move(comp));
        }
    }
    return result;
}

std::array<QuadPoint, 4> extremeQuad(const std::vector<QuadPoint> &points) {
    const QuadPoint *tl = &points[0];
    const QuadPoint *br = &points[0];
    const QuadPoint *tr = &points[0];
    const QuadPoint *bl = &points[0];
    for (const QuadPoint &p : points) {
        const float sum = p.x + p.y;
        const float diff = p.x - p.y;
        if (sum < tl->x + tl->y) tl = &p;
        if (sum > br->x + br->y) br = &p;
        if (diff > tr->x - tr->y) tr = &p;
        if (diff < bl->x - bl->y) bl = &p;
    }
    return {*tl, *tr, *br, *bl};
}

std::array<QuadPoint, 4> extremeQuadOfMask(const float *data, int32_t width,
                                            int32_t height, float threshold,
                                            int32_t minSize, int32_t &count) {
    count = 0;
    QuadPoint tl{0, 0}, br{0, 0}, tr{0, 0}, bl{0, 0};
    for (int32_t y = 0; y < height; ++y) {
        for (int32_t x = 0; x < width; ++x) {
            if (data[static_cast<size_t>(y) * width + x] < threshold) continue;
            QuadPoint p{static_cast<float>(x) + 0.5f,
                        static_cast<float>(y) + 0.5f};
            if (count == 0) {
                tl = br = tr = bl = p;
            } else {
                if (p.x + p.y < tl.x + tl.y) tl = p;
                if (p.x + p.y > br.x + br.y) br = p;
                if (p.x - p.y > tr.x - tr.y) tr = p;
                if (p.x - p.y < bl.x - bl.y) bl = p;
            }
            ++count;
        }
    }
    return {tl, tr, br, bl};
}

}  // namespace

std::optional<DocumentResult> detectDocumentQuad(
    const float *head, const std::vector<int64_t> &shape,
    const LetterboxGeo &geo, const DocumentQuadOptions &opts) {
    if (head == nullptr) return std::nullopt;
    if (!std::isfinite(opts.score) || opts.score < 0.0f || opts.score > 1.0f) {
        throw DecodeError("document quad: score must be finite within 0..1");
    }
    int64_t values = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) throw DecodeError("document quad: shape axis is empty");
        values *= dim;
    }
    if (values != 8) {
        throw DecodeError("document quad: expected eight coordinates");
    }
    for (int i = 0; i < 8; ++i) {
        if (!std::isfinite(head[i])) {
            throw DecodeError("document quad: output carries a non-finite coordinate");
        }
    }

    const float modelW = static_cast<float>(geo.dstW);
    const float modelH = static_cast<float>(geo.dstH);
    std::array<QuadPoint, 4> modelQuad{};
    for (int i = 0; i < 4; ++i) {
        float x = head[i * 2];
        float y = head[i * 2 + 1];
        if (opts.normalized) {
            x *= modelW;
            y *= modelH;
        }
        modelQuad[i] = {x, y};
    }
    const std::array<QuadPoint, 4> source = mapQuad(modelQuad, geo);
    if (quadArea(source) <= 1e-3f) {
        throw DecodeError("document quad: corners describe a degenerate quad");
    }
    return toResult(source, opts.score);
}

std::optional<DocumentResult> detectDocumentMask(
    const float *head, const std::vector<int64_t> &shape,
    const LetterboxGeo &geo, const DocumentMaskOptions &opts) {
    if (head == nullptr) return std::nullopt;
    if (shape.size() < 2 || shape.size() > 4) {
        throw DecodeError("document mask: expected [H,W], [1,H,W], "
                          "[1,1,H,W] or [1,C,H,W]");
    }
    const int32_t height = static_cast<int32_t>(shape[shape.size() - 2]);
    const int32_t width = static_cast<int32_t>(shape[shape.size() - 1]);
    if (height <= 0 || width <= 0) {
        throw DecodeError("document mask: an output axis is empty");
    }
    if (!(opts.threshold >= 0.0f && opts.threshold <= 1.0f) ||
        !std::isfinite(opts.threshold)) {
        throw DecodeError("document mask: threshold must be finite within 0..1");
    }
    if (opts.minSize <= 0) {
        throw DecodeError("document mask: minSize must be positive");
    }

    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(head[i])) {
            throw DecodeError("document mask: output carries a non-finite pixel");
        }
    }
    std::vector<float> selected(total);
    std::copy(head, head + total, selected.begin());

    if (opts.activation == DocMaskActivation::Sigmoid) {
        std::transform(selected.begin(), selected.end(), selected.begin(), sigmoid);
    } else if (opts.activation == DocMaskActivation::Auto) {
        const auto [low, high] = std::minmax_element(selected.begin(), selected.end());
        if (*low < 0.0f || *high > 1.2f) {
            std::transform(selected.begin(), selected.end(), selected.begin(), sigmoid);
        }
    }

    std::array<QuadPoint, 4> modelQuad{};
    if (opts.region == DocMaskRegion::All) {
        int32_t count = 0;
        modelQuad = extremeQuadOfMask(selected.data(), width, height,
                                      opts.threshold, opts.minSize, count);
        if (count < opts.minSize) return std::nullopt;
    } else {
        std::vector<Component> parts =
            components(selected.data(), width, height, opts.threshold);
        const auto largest = std::max_element(
            parts.begin(), parts.end(),
            [](const Component &a, const Component &b) { return a.count < b.count; });
        if (largest == parts.end() || largest->count < opts.minSize) return std::nullopt;
        if (largest->boundary.size() < 4) return std::nullopt;
        modelQuad = extremeQuad(largest->boundary);
    }

    const std::array<QuadPoint, 4> source = mapQuad(modelQuad, geo);
    if (quadArea(source) <= 1e-3f) return std::nullopt;
    return toResult(source, 1.0f);
}

}  // namespace ortv
