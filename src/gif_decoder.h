#ifndef PHP_ORT_VISION_GIF_DECODER_H
#define PHP_ORT_VISION_GIF_DECODER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"

namespace ortv {

/* Decode a GIF (giflib) staged buffer into an owned RGB ImageBuffer.  Only the
 * first frame is decoded; the transparent palette index is flattened onto black.
 * Throws DecodeError on failure or limit violation.  When the extension is built
 * without GIF the linked stub reports unavailable. */
void decodeGif(const uint8_t *bytes, size_t length,
               const DecodeLimits &limits, ImageBuffer &out);

/* Reports whether the GIF backend was compiled in. */
bool gifDecoderAvailable();

}  // namespace ortv

#endif  // PHP_ORT_VISION_GIF_DECODER_H
