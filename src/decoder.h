/*
 * Decoder dispatch: sniff the container format and hand the staged bytes to
 * the matching JPEG / PNG / WebP / GIF / AVIF adapter.  GD is a separate
 * adapter and is never on this path.
 */

#ifndef PHP_ORT_VISION_DECODER_H
#define PHP_ORT_VISION_DECODER_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "image_buffer.h"

namespace ortv {

enum class ImageFormat { Jpeg, Png, Webp, Gif, Avif };

/* Identify the format from the leading bytes.  Returns false when the magic
 * does not match a v1-supported container. */
bool sniffFormat(const uint8_t *bytes, size_t length, ImageFormat &out);

/* Decode staged compressed bytes into an owned RGB ImageBuffer.  Throws
 * DecodeError on unsupported format, decode failure or limit violation. */
bool decodeImage(const uint8_t *bytes, size_t length,
                 const DecodeLimits &limits, ImageBuffer &out,
                 std::string &error);

/* Decode staged compressed bytes into one ImageBuffer per frame.  Animated
 * WebP/GIF emit their full frame sequence; static containers fall back to a
 * single frame.  Throws DecodeError on unsupported format, decode failure or
 * limit violation. */
bool decodeFrames(const uint8_t *bytes, size_t length,
                  const DecodeLimits &limits,
                  std::vector<ImageBuffer> &frames, std::string &error);

}  // namespace ortv

#endif  // PHP_ORT_VISION_DECODER_H
