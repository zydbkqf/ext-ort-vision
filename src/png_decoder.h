#ifndef PHP_ORT_VISION_PNG_DECODER_H
#define PHP_ORT_VISION_PNG_DECODER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"

namespace ortv {

/* Decode a PNG (libpng) staged buffer into an owned RGB ImageBuffer.  Palette
 * and grayscale images are expanded to RGB; alpha is flattened onto black.
 * Throws DecodeError on failure. */
void decodePng(const uint8_t *bytes, size_t length,
               const DecodeLimits &limits, ImageBuffer &out);

}  // namespace ortv

#endif  // PHP_ORT_VISION_PNG_DECODER_H
