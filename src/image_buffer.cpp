#include "image_buffer.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

#include "vision_error.h"

namespace ortv {

void ImageBuffer::checkLimits(int32_t w, int32_t h, const DecodeLimits &limits,
                              const char *what) {
    if (w <= 0 || h <= 0) {
        throw DecodeError(std::string(what) + ": image has non-positive size");
    }
    if (w > limits.maxDimension || h > limits.maxDimension) {
        throw DecodeError(std::string(what) + ": image dimension exceeds " +
                          std::to_string(limits.maxDimension) + " pixels");
    }
    const size_t sw = static_cast<size_t>(w);
    const size_t sh = static_cast<size_t>(h);
    if (sw > std::numeric_limits<size_t>::max() / sh) {
        throw DecodeError(std::string(what) + ": pixel count overflows size_t");
    }
    const size_t pixels = sw * sh;
    if (pixels > limits.maxPixels) {
        throw DecodeError(std::string(what) + ": image exceeds " +
                          std::to_string(limits.maxPixels) + " pixels");
    }
}

void ImageBuffer::allocate(int32_t w, int32_t h, const DecodeLimits &limits,
                           const char *what) {
    checkLimits(w, h, limits, what);
    const size_t sw = static_cast<size_t>(w);
    const size_t sh = static_cast<size_t>(h);
    const size_t ch = static_cast<size_t>(channels);
    if (sw > std::numeric_limits<size_t>::max() / ch) {
        throw DecodeError(std::string(what) + ": row stride overflows size_t");
    }
    const size_t stride = sw * ch;
    if (stride > std::numeric_limits<size_t>::max() / sh) {
        throw DecodeError(std::string(what) + ": pixel buffer overflows size_t");
    }
    const size_t bytes = stride * sh;

    data.reset(new uint8_t[bytes]);
    width = w;
    height = h;
    rowStride = stride;
}

const uint8_t *ImageBuffer::pixelAt(int32_t x, int32_t y) const {
    return data.get() + static_cast<size_t>(y) * rowStride +
           static_cast<size_t>(x) * channels;
}

uint8_t *ImageBuffer::pixelAt(int32_t x, int32_t y) {
    return const_cast<uint8_t *>(
        static_cast<const ImageBuffer *>(this)->pixelAt(x, y));
}

void compositeBlack(uint8_t &r, uint8_t &g, uint8_t &b, uint8_t alpha) {
    if (alpha == 255) {
        return;
    }
    if (alpha == 0) {
        r = g = b = 0;
        return;
    }
    const uint16_t a = alpha;
    r = static_cast<uint8_t>((static_cast<uint16_t>(r) * a + 127) / 255);
    g = static_cast<uint8_t>((static_cast<uint16_t>(g) * a + 127) / 255);
    b = static_cast<uint8_t>((static_cast<uint16_t>(b) * a + 127) / 255);
}

void applyOrientation(ImageBuffer &img, int orientation) {
    if (img.empty()) {
        return;
    }
    if (orientation < 1 || orientation > 8) {
        throw DecodeError("unsupported EXIF orientation " +
                          std::to_string(orientation));
    }
    if (orientation == 1) {
        return;
    }

    const int32_t sw = img.width;
    const int32_t sh = img.height;
    const bool swap = (orientation == 5 || orientation == 6 ||
                       orientation == 7 || orientation == 8);
    const int32_t dw = swap ? sh : sw;
    const int32_t dh = swap ? sw : sh;

    ImageBuffer dst;
    dst.channels = img.channels;
    if (static_cast<size_t>(dw) > std::numeric_limits<size_t>::max() / dst.channels) {
        throw DecodeError("orientation transform: row stride overflows size_t");
    }
    dst.rowStride = static_cast<size_t>(dw) * dst.channels;
    if (dst.rowStride > std::numeric_limits<size_t>::max() / static_cast<size_t>(dh)) {
        throw DecodeError("orientation transform: buffer overflows size_t");
    }
    dst.data.reset(new uint8_t[dst.rowStride * static_cast<size_t>(dh)]);
    dst.width = dw;
    dst.height = dh;

    auto src = [&](int32_t x, int32_t y) -> const uint8_t * {
        return img.pixelAt(x, y);
    };

    for (int32_t y = 0; y < dh; ++y) {
        for (int32_t x = 0; x < dw; ++x) {
            int32_t sx = x;
            int32_t sy = y;
            switch (orientation) {
                case 2: sx = sw - 1 - x; break;
                case 3: sx = sw - 1 - x; sy = sh - 1 - y; break;
                case 4: sy = sh - 1 - y; break;
                case 5: sx = y; sy = x; break;
                case 6: sx = y; sy = sh - 1 - x; break;
                case 7: sx = sw - 1 - y; sy = sh - 1 - x; break;
                case 8: sx = sw - 1 - y; sy = x; break;
                default: break;
            }
            const uint8_t *sp = src(sx, sy);
            uint8_t *dp = dst.pixelAt(x, y);
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
        }
    }

    img.data = std::move(dst.data);
    img.width = dst.width;
    img.height = dst.height;
    img.rowStride = dst.rowStride;
}

}  // namespace ortv
