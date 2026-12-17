/*
 * PaddleOCR DB (Differentiable Binarization) text-line detection decoder:
 * binarize the probability map, 8-connected components, convex hull, minimum
 * area rectangle, unclip expansion, ordered quad mapped back through the
 * letterbox geometry.  Pure C++ over plain arrays; no Zend objects or ORT
 * handles.
 */

#ifndef PHP_ORT_VISION_DB_DETECTION_H
#define PHP_ORT_VISION_DB_DETECTION_H

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "preprocess.h"

namespace ortv {

struct QuadPoint {
    float x = 0.0f;
    float y = 0.0f;
};

/* One detected text line in source pixels: axis-aligned bounds plus the ordered
 * quad (top-left, top-right, bottom-right, bottom-left). */
struct TextRegion {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    std::array<QuadPoint, 4> quad{};
};

/* One recognized line paired with the region it was actually sampled from.
 * `rotation` is 0 or 180, set by the optional per-crop angle classifier. */
struct OcrLine {
    std::string text;
    float score = 0.0f;
    int32_t rotation = 0;
    TextRegion box;
};

struct DbDetectionOptions {
    /* Probability threshold on the DB map; PaddleOCR inference default 0.3. */
    float scoreThreshold = 0.3f;
    /* PaddleOCR `unclip_ratio`: expansion after the minimum-area rectangle. */
    float unclipRatio = 1.5f;
    /* Components smaller than this in model pixels are noise. */
    int32_t minSize = 3;
    int32_t maxDetections = 300;
};

/*
 * Decode a probability map shaped [1, 1, H, W] or [1, H, W].  Each 8-connected
 * component above the threshold becomes one detection; its minimum-area
 * rectangle is expanded by `unclipRatio`, mapped back through `geo`, and
 * returned best-first, at most `maxDetections`.  Throws DecodeError on a
 * non-finite map, an out-of-range option, or an empty axis.
 */
std::vector<TextRegion> detectPaddleDb(const float *map, int64_t height,
                                       int64_t width,
                                       const LetterboxGeo &geo,
                                       const DbDetectionOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_DB_DETECTION_H
