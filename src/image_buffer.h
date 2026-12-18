/*
 * Vision internal image buffer and decode limits.
 *
 * The v1 internal format is a single owned, contiguous, row-major RGB uint8
 * buffer in HWC order.  Every decoder adapter produces this same format; the
 * rest of the extension never sees JPEG/PNG/GD native pixel layouts.
 */

#ifndef PHP_ORT_VISION_IMAGE_BUFFER_H
#define PHP_ORT_VISION_IMAGE_BUFFER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ortv {

/* Hard ceilings for an external, untrusted image.  Kept here so every
 * decoder adapter enforces the same budget before allocating pixel memory. */
struct DecodeLimits {
    size_t maxCompressedBytes = 64u * 1024 * 1024;
    int32_t maxDimension = 16384;
    size_t maxPixels = 64u * 1024 * 1024;
};

struct ImageBuffer {
    std::unique_ptr<uint8_t[]> data;
    int32_t width = 0;
    int32_t height = 0;
    int32_t channels = 3;
    size_t rowStride = 0;

    size_t byteSize() const { return rowStride * static_cast<size_t>(height); }
    bool empty() const { return data == nullptr || width <= 0 || height <= 0; }

    /* Allocate the pixel storage for width*height RGB; throws std::bad_alloc
     * (or ConversionError) when the size overflows or exceeds the limits. */
    void allocate(int32_t width, int32_t height, const DecodeLimits &limits,
                  const char *what);

    /* Validate dimensions against the decode budget without allocating.  A
     * decoder gates here after reading the container header but before the
     * expensive pixel/coefficient allocation. */
    static void checkLimits(int32_t width, int32_t height,
                            const DecodeLimits &limits, const char *what);

    const uint8_t *pixelAt(int32_t x, int32_t y) const;
    uint8_t *pixelAt(int32_t x, int32_t y);
};

/*
 * Flatten an RGBA pixel onto a black background using
 * C_out = alpha * C_src + (1 - alpha) * C_bg, with bg = 0.  alpha is the
 * 8-bit alpha divided by 255; the result rounds to the nearest uint8.
 */
void compositeBlack(uint8_t &r, uint8_t &g, uint8_t &b, uint8_t alpha);

/*
 * Apply an EXIF / eXIf orientation value (1..8) in place.  Orientations 5,
 * 6, 7, 8 swap the image dimensions.  Values outside 1..8 are rejected.
 * The decoded buffer already holds RGB, so the transform works on pixels.
 */
void applyOrientation(ImageBuffer &img, int orientation);

}  // namespace ortv

#endif  // PHP_ORT_VISION_IMAGE_BUFFER_H
