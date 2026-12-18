#include "db_detection.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

using Quad = std::array<QuadPoint, 4>;

struct Component {
    float scoreSum = 0.0f;
    int32_t count = 0;
    std::vector<QuadPoint> boundary;
};

void validateOptions(const DbDetectionOptions &opts) {
    if (!(opts.scoreThreshold >= 0.0f && opts.scoreThreshold <= 1.0f)) {
        throw DecodeError("DB scoreThreshold must be within 0..1");
    }
    if (!(opts.unclipRatio >= 0.0f) || !std::isfinite(opts.unclipRatio)) {
        throw DecodeError("DB unclipRatio must be finite and non-negative");
    }
    if (opts.minSize <= 0) {
        throw DecodeError("DB minSize must be positive");
    }
    if (opts.minSize > 4096) {
        throw DecodeError("DB minSize exceeds 4096 pixels");
    }
    if (opts.maxDetections <= 0) {
        throw DecodeError("DB maxDetections must be positive");
    }
}

/* 8-connected: a thin stroke can be diagonally connected, and treating it as
 * two strokes would emit two boxes for one line. */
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

            Component component;
            queue.clear();
            queue.push_back(index);
            visited[index] = 1;

            for (size_t head = 0; head < queue.size(); ++head) {
                const size_t current = queue[head];
                const int32_t cx =
                    static_cast<int32_t>(current % static_cast<size_t>(width));
                const int32_t cy =
                    static_cast<int32_t>(current / static_cast<size_t>(width));
                component.scoreSum += data[current];
                ++component.count;

                bool onBoundary = false;
                for (int32_t dy = -1; dy <= 1; ++dy) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        const int32_t nx = cx + dx;
                        const int32_t ny = cy + dy;
                        if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
                            onBoundary = true;
                            continue;
                        }
                        const size_t neighbor =
                            static_cast<size_t>(ny) * width + nx;
                        if (data[neighbor] < threshold) {
                            if (dx == 0 || dy == 0) {
                                onBoundary = true;
                            }
                            continue;
                        }
                        if (visited[neighbor] == 0) {
                            visited[neighbor] = 1;
                            queue.push_back(neighbor);
                        }
                    }
                }
                if (onBoundary) {
                    component.boundary.push_back(
                        QuadPoint{static_cast<float>(cx) + 0.5f,
                                  static_cast<float>(cy) + 0.5f});
                }
            }

            if (component.count > 0) {
                result.push_back(std::move(component));
            }
        }
    }
    return result;
}

float cross(const QuadPoint &o, const QuadPoint &a, const QuadPoint &b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

std::vector<QuadPoint> convexHull(std::vector<QuadPoint> points) {
    if (points.size() <= 2) {
        return points;
    }
    std::sort(points.begin(), points.end(),
              [](const QuadPoint &a, const QuadPoint &b) {
                  return a.x < b.x || (a.x == b.x && a.y < b.y);
              });
    points.erase(std::unique(points.begin(), points.end(),
                             [](const QuadPoint &a, const QuadPoint &b) {
                                 return a.x == b.x && a.y == b.y;
                             }),
                 points.end());
    if (points.size() <= 2) {
        return points;
    }

    std::vector<QuadPoint> hull(points.size() * 2);
    size_t k = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        while (k >= 2 && cross(hull[k - 2], hull[k - 1], points[i]) <= 0.0f) {
            --k;
        }
        hull[k++] = points[i];
    }
    for (size_t i = points.size() - 1, t = k + 1; i > 0; --i) {
        while (k >= t &&
               cross(hull[k - 2], hull[k - 1], points[i - 1]) <= 0.0f) {
            --k;
        }
        hull[k++] = points[i - 1];
    }
    hull.resize(k - 1);
    return hull;
}

struct Rect {
    QuadPoint center;
    float ux = 1.0f;
    float uy = 0.0f;
    float vx = 0.0f;
    float vy = 1.0f;
    float halfU = 0.0f;
    float halfV = 0.0f;
};

/* Minimum-area rectangle over a convex hull. The hull is small for text lines,
 * so the O(h^2) projection over every hull edge is preferable to a rotating
 * calipers whose tie handling is easy to get subtly wrong. */
Rect minimumAreaRect(const std::vector<QuadPoint> &hull,
                     float boundsX0, float boundsY0, float boundsX1,
                     float boundsY1) {
    Rect best;
    if (hull.size() < 3) {
        best.center = {(boundsX0 + boundsX1) * 0.5f,
                       (boundsY0 + boundsY1) * 0.5f};
        best.halfU = (boundsX1 - boundsX0) * 0.5f;
        best.halfV = (boundsY1 - boundsY0) * 0.5f;
        return best;
    }

    float bestArea = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < hull.size(); ++i) {
        const QuadPoint &a = hull[i];
        const QuadPoint &b = hull[(i + 1) % hull.size()];
        const float dx = b.x - a.x;
        const float dy = b.y - a.y;
        const float length = std::sqrt(dx * dx + dy * dy);
        if (!(length > 1e-6f)) {
            continue;
        }
        const float ux = dx / length;
        const float uy = dy / length;
        const float vx = -uy;
        const float vy = ux;

        float minU = std::numeric_limits<float>::infinity();
        float maxU = -minU;
        float minV = minU;
        float maxV = -minU;
        for (const QuadPoint &p : hull) {
            const float pu = p.x * ux + p.y * uy;
            const float pv = p.x * vx + p.y * vy;
            minU = std::min(minU, pu);
            maxU = std::max(maxU, pu);
            minV = std::min(minV, pv);
            maxV = std::max(maxV, pv);
        }
        const float area = (maxU - minU) * (maxV - minV);
        if (area < bestArea) {
            bestArea = area;
            const float centerU = (minU + maxU) * 0.5f;
            const float centerV = (minV + maxV) * 0.5f;
            best.center = {centerU * ux + centerV * vx,
                           centerU * uy + centerV * vy};
            best.ux = ux;
            best.uy = uy;
            best.vx = vx;
            best.vy = vy;
            best.halfU = (maxU - minU) * 0.5f;
            best.halfV = (maxV - minV) * 0.5f;
        }
    }
    return best;
}

QuadPoint corner(const Rect &rect, float signU, float signV) {
    return {rect.center.x + rect.ux * rect.halfU * signU +
                rect.vx * rect.halfV * signV,
            rect.center.y + rect.uy * rect.halfU * signU +
                rect.vy * rect.halfV * signV};
}

Quad orderedQuad(QuadPoint a, QuadPoint b, QuadPoint c, QuadPoint d) {
    std::vector<QuadPoint> p = {a, b, c, d};
    const float cx = (a.x + b.x + c.x + d.x) * 0.25f;
    const float cy = (a.y + b.y + c.y + d.y) * 0.25f;
    std::sort(p.begin(), p.end(), [cx, cy](const QuadPoint &l,
                                           const QuadPoint &r) {
        return std::atan2(l.y - cy, l.x - cx) <
               std::atan2(r.y - cy, r.x - cx);
    });
    size_t start = 0;
    for (size_t i = 1; i < p.size(); ++i) {
        if (p[i].x + p[i].y < p[start].x + p[start].y) {
            start = i;
        }
    }
    Quad quad;
    quad[0] = p[start];
    quad[1] = p[(start + 1) % 4];
    quad[2] = p[(start + 2) % 4];
    quad[3] = p[(start + 3) % 4];
    return quad;
}

QuadPoint mapPoint(QuadPoint p, const LetterboxGeo &geo) {
    const float invScale = geo.scale > 0.0f ? 1.0f / geo.scale : 1.0f;
    const float maxX = static_cast<float>(geo.srcW);
    const float maxY = static_cast<float>(geo.srcH);
    return {std::clamp((p.x - geo.padX) * invScale, 0.0f, maxX),
            std::clamp((p.y - geo.padY) * invScale, 0.0f, maxY)};
}

}  // namespace

std::vector<TextRegion> detectPaddleDb(const float *map, int64_t height,
                                     int64_t width,
                                     const LetterboxGeo &geo,
                                     const DbDetectionOptions &opts) {
    validateOptions(opts);
    if (map == nullptr || height <= 0 || width <= 0) {
        throw DecodeError("DB map has an empty axis");
    }

    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0; i < total; ++i) {
        if (!std::isfinite(map[i])) {
            throw DecodeError("DB probability map carries a non-finite value");
        }
    }

    std::vector<TextRegion> regions;
    for (const Component &component :
         components(map, static_cast<int32_t>(width),
                    static_cast<int32_t>(height), opts.scoreThreshold)) {
        if (component.count < sizeProduct(opts.minSize, opts.minSize, "DB minSize")) {
            continue;
        }

        float boundsX0 = std::numeric_limits<float>::infinity();
        float boundsY0 = std::numeric_limits<float>::infinity();
        float boundsX1 = -std::numeric_limits<float>::infinity();
        float boundsY1 = -std::numeric_limits<float>::infinity();
        for (const QuadPoint &p : component.boundary) {
            boundsX0 = std::min(boundsX0, p.x);
            boundsY0 = std::min(boundsY0, p.y);
            boundsX1 = std::max(boundsX1, p.x);
            boundsY1 = std::max(boundsY1, p.y);
        }
        if (!(boundsX1 > boundsX0) || !(boundsY1 > boundsY0)) {
            continue;
        }

        const Rect rect = minimumAreaRect(convexHull(component.boundary),
                                          boundsX0, boundsY0, boundsX1, boundsY1);
        if (rect.halfU * 2.0f < opts.minSize ||
            rect.halfV * 2.0f < opts.minSize) {
            continue;
        }

        /* PaddleOCR offsets a polygon by `area * ratio / perimeter`; for a
         * rectangle that is the same distance on all four sides. */
        const float area = 4.0f * rect.halfU * rect.halfV;
        const float perimeter = 4.0f * (rect.halfU + rect.halfV);
        const float distance =
            perimeter > 0.0f ? area * opts.unclipRatio / perimeter : 0.0f;
        const float halfU = rect.halfU + distance;
        const float halfV = rect.halfV + distance;

        const Rect grown{rect.center, rect.ux, rect.uy, rect.vx, rect.vy,
                         halfU, halfV};
        Quad quad = orderedQuad(
            corner(grown, -1.0f, -1.0f), corner(grown, 1.0f, -1.0f),
            corner(grown, 1.0f, 1.0f), corner(grown, -1.0f, 1.0f));

        for (QuadPoint &p : quad) {
            p = mapPoint(p, geo);
        }

        TextRegion region;
        region.score =
            component.scoreSum / static_cast<float>(component.count);
        region.quad = quad;
        region.x1 = std::min({quad[0].x, quad[1].x, quad[2].x, quad[3].x});
        region.y1 = std::min({quad[0].y, quad[1].y, quad[2].y, quad[3].y});
        region.x2 = std::max({quad[0].x, quad[1].x, quad[2].x, quad[3].x});
        region.y2 = std::max({quad[0].y, quad[1].y, quad[2].y, quad[3].y});
        if (!(region.x2 > region.x1) || !(region.y2 > region.y1)) {
            continue;
        }
        regions.push_back(std::move(region));
    }

    std::sort(regions.begin(), regions.end(),
              [](const TextRegion &a, const TextRegion &b) {
                  return a.score > b.score;
              });
    if (regions.size() > static_cast<size_t>(opts.maxDetections)) {
        regions.resize(static_cast<size_t>(opts.maxDetections));
    }
    return regions;
}

}  // namespace ortv
