#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "vision_error.h"

namespace ortv {

namespace {

constexpr int32_t kMaxModelDimension = 4096;
constexpr size_t kMaxModelPixels = 4096u * 4096u;

void sampleBilinear(const ImageBuffer &img, float sx, float sy,
                   uint8_t &r, uint8_t &g, uint8_t &b) {
    const int32_t sw = img.width;
    const int32_t sh = img.height;
    sx = std::clamp(sx, 0.0f, static_cast<float>(sw - 1));
    sy = std::clamp(sy, 0.0f, static_cast<float>(sh - 1));

    const int32_t x0 = static_cast<int32_t>(std::floor(sx));
    const int32_t y0 = static_cast<int32_t>(std::floor(sy));
    const int32_t x1 = std::min(x0 + 1, sw - 1);
    const int32_t y1 = std::min(y0 + 1, sh - 1);
    const float wx = sx - static_cast<float>(x0);
    const float wy = sy - static_cast<float>(y0);

    const uint8_t *p00 = img.pixelAt(x0, y0);
    const uint8_t *p10 = img.pixelAt(x1, y0);
    const uint8_t *p01 = img.pixelAt(x0, y1);
    const uint8_t *p11 = img.pixelAt(x1, y1);

    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w10 = (1.0f - wy) * wx;
    const float w01 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    r = static_cast<uint8_t>(std::lround(
        w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]));
    g = static_cast<uint8_t>(std::lround(
        w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]));
    b = static_cast<uint8_t>(std::lround(
        w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]));
}

}  // namespace

ModelInput letterboxRgb(const ImageBuffer &img, int32_t dstW, int32_t dstH,
                        int32_t pad) {
    if (img.empty() || img.width <= 0 || img.height <= 0) {
        throw DecodeError("letterbox: source image is empty");
    }
    if (dstW <= 0 || dstH <= 0) {
        throw DecodeError("letterbox: target size must be positive");
    }
    if (dstW > kMaxModelDimension || dstH > kMaxModelDimension) {
        throw DecodeError("letterbox: model dimension exceeds " +
                          std::to_string(kMaxModelDimension) + " pixels");
    }
    if (pad < 0 || pad > 255) {
        throw DecodeError("letterbox: pad must be in 0..255");
    }
    if (static_cast<size_t>(dstW) > std::numeric_limits<size_t>::max() / dstH) {
        throw DecodeError("letterbox: target size overflows");
    }
    const size_t canvasPixels = static_cast<size_t>(dstW) * dstH;
    if (canvasPixels > kMaxModelPixels) {
        throw DecodeError("letterbox: model pixels exceed the configured limit");
    }
    if (canvasPixels > std::numeric_limits<size_t>::max() / 3) {
        throw DecodeError("letterbox: canvas buffer overflows size_t");
    }

    ModelInput out;
    LetterboxGeo &geo = out.geo;
    geo.srcW = img.width;
    geo.srcH = img.height;
    geo.dstW = dstW;
    geo.dstH = dstH;

    geo.scale = std::min(static_cast<float>(dstW) / static_cast<float>(img.width),
                         static_cast<float>(dstH) / static_cast<float>(img.height));

    int32_t rw = std::lround(static_cast<float>(img.width) * geo.scale);
    int32_t rh = std::lround(static_cast<float>(img.height) * geo.scale);
    rw = std::clamp(rw, 1, dstW);
    rh = std::clamp(rh, 1, dstH);
    geo.resizedW = rw;
    geo.resizedH = rh;
    geo.scaleX = static_cast<float>(rw) / static_cast<float>(img.width);
    geo.scaleY = static_cast<float>(rh) / static_cast<float>(img.height);
    geo.padX = (dstW - rw) / 2;
    geo.padY = (dstH - rh) / 2;

    std::vector<uint8_t> canvas(canvasPixels * 3, static_cast<uint8_t>(pad));

    for (int32_t ry = 0; ry < rh; ++ry) {
        /* OpenCV INTER_LINEAR half-pixel mapping against the actual resized
         * ratios: x_s = (x_d + 0.5)/s_x - 0.5. */
        const float sy =
            (static_cast<float>(ry) + 0.5f) * static_cast<float>(img.height) /
                static_cast<float>(rh) -
            0.5f;
        for (int32_t rx = 0; rx < rw; ++rx) {
            const float sx =
                (static_cast<float>(rx) + 0.5f) * static_cast<float>(img.width) /
                    static_cast<float>(rw) -
                0.5f;
            uint8_t r, g, b;
            sampleBilinear(img, sx, sy, r, g, b);
            const size_t dst =
                (static_cast<size_t>(geo.padY + ry) * dstW + geo.padX + rx) * 3;
            canvas[dst + 0] = r;
            canvas[dst + 1] = g;
            canvas[dst + 2] = b;
        }
    }

    out.data.resize(canvasPixels * 3);
    out.width = dstW;
    out.height = dstH;

    /* NCHW: channel-major over rows and columns, normalized to 0..1. */
    for (int32_t c = 0; c < 3; ++c) {
        const size_t channelBase = static_cast<size_t>(c) * canvasPixels;
        for (size_t i = 0; i < canvasPixels; ++i) {
            out.data[channelBase + i] =
                static_cast<float>(canvas[i * 3 + c]) / 255.0f;
        }
    }
    return out;
}

}  // namespace ortv
