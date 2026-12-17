#ifndef PHP_ORT_VISION_AVIF_DECODER_H
#define PHP_ORT_VISION_AVIF_DECODER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"

namespace ortv {

/* Decode an AVIF (libavif) staged buffer into an owned RGB ImageBuffer.  Only the
 * primary image is decoded; the transparent alpha is flattened onto black.  Throws
 * DecodeError on failure or limit violation.  When the extension is built without
 * AVIF the linked stub reports unavailable. */
void decodeAvif(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out);

/* Reports whether the AVIF backend was compiled in. */
bool avifDecoderAvailable();

}  // namespace ortv

#endif  // PHP_ORT_VISION_AVIF_DECODER_H
