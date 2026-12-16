#ifndef PHP_ORT_VISION_GD_ADAPTER_H
#define PHP_ORT_VISION_GD_ADAPTER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"
#include "php.h"

namespace ortv {

/*
 * GD is an independent input adapter.  It is never on the JPEG / PNG decode
 * path: the extension decodes without relying on GD at runtime, and JPEG/PNG
 * do not call into it.  The adapter is compiled in but resolves its accessor
 * symbol lazily; when GD is not loaded, `gdAdapterAvailable()` reports
 * unavailable and `decodeFromGd()` throws, without affecting the rest of the
 * image path.
 */
bool gdAdapterAvailable();

/* Decode from a PHP GD object.  Throws DecodeError when GD is unavailable or
 * the zval is not a GD image. */
void decodeFromGd(zval *gdObject, const DecodeLimits &limits, ImageBuffer &out);

}  // namespace ortv

#endif  // PHP_ORT_VISION_GD_ADAPTER_H
