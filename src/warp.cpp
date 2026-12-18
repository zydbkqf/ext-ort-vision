#include "warp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "vision_error.h"

namespace ortv {

namespace {

struct Rgb {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

void validate(const ImageBuffer &img, const std::array<QuadPoint, 4> &quad,
              const WarpOptions &opts) {
    if (img.empty()) {
        throw DecodeError("warp source image is empty");
    }
    if (opts.width <= 0 || opts.height <= 0) {
        throw DecodeError("warp output extents must be positive");
    }
    for (const QuadPoint &p : quad) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
            throw DecodeError("warp quad has a non-finite point");
        }
    }
    const double area = 0.5 * std::abs(
        (quad[0].x * quad[1].y - quad[1].x * quad[0].y) +
        (quad[1].x * quad[2].y - quad[2].x * quad[1].y) +
        (quad[2].x * quad[3].y - quad[3].x * quad[2].y) +
        (quad[3].x * quad[0].y - quad[0].x * quad[3].y));
    if (!(area > 1e-3)) {
        throw DecodeError("warp quad has no area");
    }
    if (opts.normalize.mean.size() != 0 && opts.normalize.mean.size() != 3) {
        throw DecodeError("warp meanNormalized must have three entries");
    }
    if (opts.normalize.stdDev.size() != 0 && opts.normalize.stdDev.size() != 3) {
        throw DecodeError("warp stdNormalized must have three entries");
    }
    if (!std::isfinite(opts.normalize.scale)) {
        throw DecodeError("warp normalize.scale must be finite");
    }
    for (float mean : opts.normalize.mean) {
        if (!std::isfinite(mean)) {
            throw DecodeError("warp meanNormalized entries must be finite");
        }
    }
    for (float sd : opts.normalize.stdDev) {
        if (!(sd > 0.0f) || !std::isfinite(sd)) {
            throw DecodeError("warp stdNormalized entries must be positive");
        }
    }
}

/* Unit square -> quad, [a b c; d e f; g h 1].  Returns destination (u, v) ->
 * source pixels, which is what inverse sampling needs. */
std::array<double, 9> homography(const std::array<QuadPoint, 4> &quad) {
    const double a = quad[1].x - quad[0].x;
    const double b = quad[3].x - quad[0].x;
    const double c = quad[0].x;
    const double d = quad[1].y - quad[0].y;
    const double e = quad[3].y - quad[0].y;
    const double f = quad[0].y;
    const double px = a + b + c;
    const double py = d + e + f;
    const double residual = std::hypot(px - quad[2].x, py - quad[2].y);
    if (residual <= 0.5) {
        return {a, b, c, d, e, f, 0.0, 0.0, 1.0};
    }

    double rows[8][9] = {};
    const double uv[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
    for (int i = 0; i < 4; ++i) {
        const double u = uv[i][0];
        const double v = uv[i][1];
        const double x = quad[i].x;
        const double y = quad[i].y;
        rows[i * 2][0] = u;
        rows[i * 2][1] = v;
        rows[i * 2][2] = 1.0;
        rows[i * 2][6] = -u * x;
        rows[i * 2][7] = -v * x;
        rows[i * 2][8] = x;
        rows[i * 2 + 1][3] = u;
        rows[i * 2 + 1][4] = v;
        rows[i * 2 + 1][5] = 1.0;
        rows[i * 2 + 1][6] = -u * y;
        rows[i * 2 + 1][7] = -v * y;
        rows[i * 2 + 1][8] = y;
    }

    for (int col = 0; col < 8; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 8; ++row) {
            if (std::abs(rows[row][col]) > std::abs(rows[pivot][col])) {
                pivot = row;
            }
        }
        if (!(std::abs(rows[pivot][col]) > 1e-12)) {
            throw DecodeError("warp quad is degenerate and has no projective mapping");
        }
        if (pivot != col) {
            for (int k = col; k < 9; ++k) {
                std::swap(rows[col][k], rows[pivot][k]);
            }
        }
        const double divisor = rows[col][col];
        for (int k = col; k < 9; ++k) {
            rows[col][k] /= divisor;
        }
        for (int row = 0; row < 8; ++row) {
            if (row == col) {
                continue;
            }
            const double factor = rows[row][col];
            if (factor == 0.0) {
                continue;
            }
            for (int k = col; k < 9; ++k) {
                rows[row][k] -= factor * rows[col][k];
            }
        }
    }
    return {rows[0][8], rows[1][8], rows[2][8], rows[3][8], rows[4][8],
            rows[5][8], rows[6][8], rows[7][8], 1.0};
}

Rgb pixelAt(const ImageBuffer &img, int32_t x, int32_t y) {
    const uint8_t *p = img.pixelAt(x, y);
    return {static_cast<float>(p[0]), static_cast<float>(p[1]),
            static_cast<float>(p[2])};
}

Rgb sample(const ImageBuffer &img, double sx, double sy) {
    // Continuous coordinates measure pixel edges; bilinear interpolation is
    // indexed from pixel centres, hence the half-pixel shift.
    sx -= 0.5;
    sy -= 0.5;
    const double clampedX = std::clamp(sx, 0.0, static_cast<double>(img.width - 1));
    const double clampedY = std::clamp(sy, 0.0, static_cast<double>(img.height - 1));
    const int32_t x0 = static_cast<int32_t>(std::floor(clampedX));
    const int32_t y0 = static_cast<int32_t>(std::floor(clampedY));
    const int32_t x1 = std::min(x0 + 1, img.width - 1);
    const int32_t y1 = std::min(y0 + 1, img.height - 1);
    const float fx = static_cast<float>(clampedX - x0);
    const float fy = static_cast<float>(clampedY - y0);

    const Rgb a = pixelAt(img, x0, y0);
    const Rgb b = pixelAt(img, x1, y0);
    const Rgb c = pixelAt(img, x0, y1);
    const Rgb d = pixelAt(img, x1, y1);
    const auto mix = [fx, fy](float v00, float v10, float v01, float v11) {
        return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
               (v01 * (1.0f - fx) + v11 * fx) * fy;
    };
    return {mix(a.r, b.r, c.r, d.r), mix(a.g, b.g, c.g, d.g),
            mix(a.b, b.b, c.b, d.b)};
}

}  // namespace

WarpTensor warpQuadToTensor(const ImageBuffer &img,
                            const std::array<QuadPoint, 4> &quad,
                            const WarpOptions &opts) {
    validate(img, quad, opts);

    const auto project = homography(quad);
    const size_t pixels =
        sizeProduct(opts.width, opts.height, "warp tensor");
    const size_t floats = sizeProduct(pixels, 3, "warp tensor");

    WarpTensor out;
    out.width = opts.width;
    out.height = opts.height;
    out.data.resize(floats, 0.0f);

    const WarpNormalize &norm = opts.normalize;
    const auto normalised = [&](float value, size_t channel) {
        const float mean = norm.mean.empty() ? 0.0f : norm.mean[channel];
        const float sd = norm.stdDev.empty() ? 1.0f : norm.stdDev[channel];
        return (value * norm.scale - mean) / sd;
    };

    for (int32_t y = 0; y < opts.height; ++y) {
        const double v = (static_cast<double>(y) + 0.5) / opts.height;
        for (int32_t x = 0; x < opts.width; ++x) {
            const double u = (static_cast<double>(x) + 0.5) / opts.width;
            const double denominator =
                project[6] * u + project[7] * v + project[8];
            if (!(std::abs(denominator) > 1e-12)) {
                throw DecodeError("warp maps a destination pixel to infinity");
            }
            const double sx =
                (project[0] * u + project[1] * v + project[2]) / denominator;
            const double sy =
                (project[3] * u + project[4] * v + project[5]) / denominator;
            const Rgb rgb = sample(img, sx, sy);
            const float values[3] = {rgb.r, rgb.g, rgb.b};
            for (size_t channel = 0; channel < 3; ++channel) {
                const size_t index =
                    (channel * pixels + static_cast<size_t>(y) * opts.width) + x;
                out.data[index] = normalised(values[channel], channel);
            }
        }
    }
    return out;
}

WarpTensor flattenRgb(const ImageBuffer &img, const WarpNormalize &norm) {
    if (img.empty()) {
        throw DecodeError("flatten: source image is empty");
    }
    if (norm.mean.size() != 0 && norm.mean.size() != 3) {
        throw DecodeError("flatten mean must have three entries");
    }
    if (norm.stdDev.size() != 0 && norm.stdDev.size() != 3) {
        throw DecodeError("flatten stdDev must have three entries");
    }
    if (!std::isfinite(norm.scale)) {
        throw DecodeError("flatten normalize.scale must be finite");
    }
    for (float mean : norm.mean) {
        if (!std::isfinite(mean)) throw DecodeError("flatten mean entries must be finite");
    }
    for (float sd : norm.stdDev) {
        if (!(sd > 0.0f) || !std::isfinite(sd)) {
            throw DecodeError("flatten stdDev entries must be positive");
        }
    }

    const size_t pixels = static_cast<size_t>(img.width) * img.height;
    WarpTensor out;
    out.width = img.width;
    out.height = img.height;
    out.data.resize(pixels * 3, 0.0f);

    for (size_t channel = 0; channel < 3; ++channel) {
        const float mean = norm.mean.empty() ? 0.0f : norm.mean[channel];
        const float sd = norm.stdDev.empty() ? 1.0f : norm.stdDev[channel];
        const size_t base = channel * pixels;
        for (size_t i = 0; i < pixels; ++i) {
            const float value = static_cast<float>(img.data[i * 3 + channel]);
            out.data[base + i] = (value * norm.scale - mean) / sd;
        }
    }
    return out;
}

}  // namespace ortv
