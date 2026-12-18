#ifndef PHP_ORT_VISION_IMAGICK_ADAPTER_H
#define PHP_ORT_VISION_IMAGICK_ADAPTER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"
#include "php.h"

namespace ortv {

/*
 * Imagick is an independent input adapter.  It is never on the JPEG / PNG
 * decode path: the extension decodes without relying on imagick at runtime.
 * The adapter is compiled in and resolves the loaded `imagick` module lazily;
 * when the extension is absent, `imagickAdapterAvailable()` reports
 * unavailable and `decodeFromImagick()` throws, without affecting the rest of
 * the image path.
 *
 * There is no exported C accessor that returns the underlying MagickWand, so
 * the adapter does not link ImageMagick internals: it asks the registered
 * `Imagick` object for its encoded blob through the public method surface and
 * hands those bytes to the self-decoder.  The source format must be one the
 * built-in decoders support (JPEG / PNG / WebP / GIF / AVIF).
 */
bool imagickAdapterAvailable();

/* Decode from a PHP Imagick object.  Throws DecodeError when imagick is
 * unavailable, the zval is not an Imagick object, or the blob cannot be
 * decoded.  Throws PendingPhpException when the Imagick method itself raised
 * a PHP exception; the caller leaves EG(exception) untouched in that case. */
void decodeFromImagick(zval *imagickObject, const DecodeLimits &limits,
                       ImageBuffer &out);

}  // namespace ortv

#endif  // PHP_ORT_VISION_IMAGICK_ADAPTER_H
