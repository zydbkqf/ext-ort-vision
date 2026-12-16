#ifndef PHP_ORT_VISION_JPEG_DECODER_H
#define PHP_ORT_VISION_JPEG_DECODER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"

namespace ortv {

/* Decode a JPEG (libjpeg-turbo) staged buffer into an owned RGB ImageBuffer.
 * Throws DecodeError on failure.  CMYK / YCCK are rejected by v1. */
void decodeJpeg(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out);

}  // namespace ortv

#endif  // PHP_ORT_VISION_JPEG_DECODER_H
