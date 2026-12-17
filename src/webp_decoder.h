#ifndef PHP_ORT_VISION_WEBP_DECODER_H
#define PHP_ORT_VISION_WEBP_DECODER_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "image_buffer.h"

namespace ortv {

/* Decode a WebP (libwebp) staged buffer into an owned RGB ImageBuffer.  Only the
 * first frame is decoded; alpha is flattened onto black.  Throws DecodeError on
 * failure or limit violation.  When the extension is built without WebP the
 * linked stub reports unavailable. */
void decodeWebp(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out);

/* Decode every frame of a (possibly animated) WebP; each emitted buffer is a
 * fully composited RGB copy of that frame.  Throws DecodeError on failure or
 * limit violation. */
void decodeWebpFrames(const uint8_t *bytes, size_t length,
                      const DecodeLimits &limits,
                      std::vector<ImageBuffer> &frames);

/* Reports whether the WebP backend was compiled in. */
bool webpDecoderAvailable();

}  // namespace ortv

#endif  // PHP_ORT_VISION_WEBP_DECODER_H
