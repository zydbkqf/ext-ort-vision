/*
 * Letterbox preprocessing: an owned RGB uint8 HWC ImageBuffer is scaled to the
 * model input size preserving aspect ratio, padded with the detection-model
 * gray (114), normalized to 0..1 and laid out NCHW as one continuous float32
 * buffer.  The recorded geometry is the inverse map used to move model boxes
 * back to original image pixels.
 */

#ifndef PHP_ORT_VISION_PREPROCESS_H
#define PHP_ORT_VISION_PREPROCESS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "image_buffer.h"

namespace ortv {

/* Aspect-preserving resize + padding geometry, kept in model-input pixels. */
struct LetterboxGeo {
    int32_t srcW = 0;
    int32_t srcH = 0;
    int32_t dstW = 0;
    int32_t dstH = 0;
    float scale = 1.0f;  /* uniform ideal resize factor; used for box inverse map */
    int32_t padX = 0;    /* left padding in destination canvas */
    int32_t padY = 0;    /* top padding in destination canvas */
    float scaleX = 1.0f; /* actual forward resize ratio X: resizedW/srcW (metadata) */
    float scaleY = 1.0f; /* actual forward resize ratio Y: resizedH/srcH (metadata) */
    int32_t resizedW = 0;
    int32_t resizedH = 0;
    bool stretch = false; /* non-uniform stretch resize; inverse maps per axis */
};

/* Owned normalized NCHW float32 buffer: 1 x 3 x dstH x dstW, channel-major. */
struct ModelInput {
    std::vector<float> data;
    int32_t width = 0;
    int32_t height = 0;
    LetterboxGeo geo;
};

/* Aspect-preserving letterboxed HWC uint8 canvas plus the inverse-map geometry. */
struct LetterboxCanvas {
    ImageBuffer buffer;
    LetterboxGeo geo;
};

/* Model-input pixel -> source pixel, clamped to the source extent. */
inline void mapModelPoint(const LetterboxGeo &geo, float &x, float &y) {
    if (geo.stretch) {
        x = std::clamp(x * static_cast<float>(geo.srcW) / static_cast<float>(geo.dstW),
                       0.0f, static_cast<float>(geo.srcW));
        y = std::clamp(y * static_cast<float>(geo.srcH) / static_cast<float>(geo.dstH),
                       0.0f, static_cast<float>(geo.srcH));
        return;
    }
    const float inv = geo.scale > 0.0f ? 1.0f / geo.scale : 1.0f;
    x = std::clamp((x - geo.padX) * inv, 0.0f, static_cast<float>(geo.srcW));
    y = std::clamp((y - geo.padY) * inv, 0.0f, static_cast<float>(geo.srcH));
}

/* Source pixel -> model-input pixel (inverse of mapModelPoint, unbounded). */
inline void mapSourcePoint(const LetterboxGeo &geo, float &x, float &y) {
    x = x * geo.scale + geo.padX;
    y = y * geo.scale + geo.padY;
}

/*
 * Resize `img` to dstW x dstH with the OpenCV 8U INTER_LINEAR separable
 * fixed-point kernel.  Returns an owned RGB uint8 HWC buffer; no padding or
 * normalization is applied.  Throws DecodeError on an empty source or an
 * overflowing target size.
 */
ImageBuffer resizeRgb(const ImageBuffer &img, int32_t dstW, int32_t dstH);

/*
 * Classification preprocessing: resize the shorter edge to `shortest` keeping
 * the aspect ratio, then center-crop to dstW x dstH (torchvision
 * Resize(shortest) -> CenterCrop(dstW, dstH)).  The resized shorter edge must
 * be at least dstW/dstH; throws DecodeError otherwise.
 */
ImageBuffer classifierCrop(const ImageBuffer &img, int32_t shortest,
                            int32_t dstW, int32_t dstH);

/*
 * Letterbox `img` to dstW x dstH as an HWC uint8 canvas, padded with gray
 * `pad` (0..255).  No normalization or channel reorder is applied; the geo
 * carries the inverse map for model-point -> source-pixel mapping.
 */
LetterboxCanvas letterboxBuffer(const ImageBuffer &img, int32_t dstW,
                                int32_t dstH, int32_t pad = 114);

/*
 * Letterbox `img` to dstW x dstH, pad with gray `pad` (default 114, 0..255),
 * then produce the normalized NCHW float32 buffer.  Throws DecodeError on an
 * empty source, an out-of-range pad, or an overflowing target size.
 */
ModelInput letterboxRgb(const ImageBuffer &img, int32_t dstW, int32_t dstH,
                        int32_t pad = 114);

}  // namespace ortv

#endif  // PHP_ORT_VISION_PREPROCESS_H
