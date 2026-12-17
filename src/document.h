/*
 * Document layout decoders: a direct four-corner regressor and a
 * segmentation-mask boundary quad.  Pure C++ over plain arrays; no Zend
 * objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_DOCUMENT_H
#define PHP_ORT_VISION_DOCUMENT_H

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "db_detection.h"
#include "preprocess.h"

namespace ortv {

/* One detected document quad in source pixels: bounds plus ordered corners. */
struct DocumentResult {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    std::array<QuadPoint, 4> quad{};
};

struct DocumentQuadOptions {
    /* Coordinates are normalized to [0,1] over the model input; false for a
     * head that already emits model pixels. */
    bool normalized = true;
    /* The regressor has no class score; this attached value is reported. */
    float score = 1.0f;
};

enum class DocMaskActivation { Auto, None, Sigmoid };
enum class DocMaskRegion { All, Largest };

struct DocumentMaskOptions {
    float threshold = 0.5f;
    int32_t minSize = 64;
    DocMaskActivation activation = DocMaskActivation::Auto;
    DocMaskRegion region = DocMaskRegion::All;
};

/*
 * Decode a direct corner regressor.  Accepts eight coordinates in shapes
 * [8], [1,8], [4,2], [1,4,2], [1,1,4,2], ordered TL, TR, BR, BL in model
 * space, mapped through `geo`.  Returns nullopt for a degenerate quad; throws
 * DecodeError on a non-finite coordinate or an unsupported shape.
 */
std::optional<DocumentResult> detectDocumentQuad(
    const float *head, const std::vector<int64_t> &shape,
    const LetterboxGeo &geo, const DocumentQuadOptions &opts);

/*
 * Decode a document boundary from a binary/segmentation mask.  Accepted
 * shapes [H,W], [1,H,W], [1,1,H,W], [1,C,H,W] (channel 0).  Foreground
 * extremes give TL/TR/BR/BL; nullopt when the foreground is below minSize or
 * the quad is degenerate.
 */
std::optional<DocumentResult> detectDocumentMask(
    const float *head, const std::vector<int64_t> &shape,
    const LetterboxGeo &geo, const DocumentMaskOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_DOCUMENT_H
