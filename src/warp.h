/*
 * Projective quad warp for the OCR recognition path.  A rotated text line's
 * bounding rectangle holds background, so the recogniser samples the ordered
 * quad itself and maps it to a horizontal strip.  Affine fast path for rotated
 * rectangles, full 8x8 DLT homography otherwise; bilinear source sampling with
 * the half-pixel centre offset.  Pure C++ over the owned RGB ImageBuffer.
 */

#ifndef PHP_ORT_VISION_WARP_H
#define PHP_ORT_VISION_WARP_H

#include <array>
#include <cstdint>
#include <vector>

#include "db_detection.h"
#include "image_buffer.h"

namespace ortv {

/* Per-channel normalization applied after the 0..255 sample:
 * (value * scale - mean) / std.  Empty mean/std fall back to 0 / 1. */
struct WarpNormalize {
    float scale = 1.0f / 255.0f;
    std::vector<float> mean;
    std::vector<float> stdDev;
};

struct WarpOptions {
    int32_t width = 0;
    int32_t height = 0;
    WarpNormalize normalize;
};

/* Owned NCHW float32 buffer: 1 x 3 x height x width, channel-major. */
struct WarpTensor {
    std::vector<float> data;
    int32_t width = 0;
    int32_t height = 0;
};

/*
 * Sample `quad` (ordered TL, TR, BR, BL) out of `img` into a width x height
 * RGB tensor.  Throws DecodeError on an empty source, a non-positive extent,
 * a non-finite or zero-area quad, or an invalid normalize config.
 */
WarpTensor warpQuadToTensor(const ImageBuffer &img,
                            const std::array<QuadPoint, 4> &quad,
                            const WarpOptions &opts);

/*
 * Pack an already-sized owned RGB buffer into a normalized NCHW float32 tensor
 * without resampling.  Used by the aligned face crop.  Throws DecodeError on an
 * empty source or an invalid normalize config.
 */
WarpTensor flattenRgb(const ImageBuffer &img, const WarpNormalize &norm);

}  // namespace ortv

#endif  // PHP_ORT_VISION_WARP_H
