#ifndef PHP_ORT_VISION_GD_ADAPTER_H
#define PHP_ORT_VISION_GD_ADAPTER_H

#include <cstddef>
#include <cstdint>

#include "image_buffer.h"
#include "php.h"

namespace ortv {

/*
 * GD is an independent input adapter.  It is never on the JPEG / PNG decode
 * path: the extension builds and decodes without GD, and JPEG/PNG do not call
 * into it.  The real pixel read is wired behind HAVE_ORT_VISION_GD; when the
 * adapter is not built, this reports unavailable instead of failing the core
 * image path.
 */
bool gdAdapterAvailable();

/* Decode from a PHP GD object.  Only compiled when HAVE_ORT_VISION_GD is
 * defined; otherwise throws DecodeError. */
void decodeFromGd(zval *gdObject, const DecodeLimits &limits, ImageBuffer &out);

}  // namespace ortv

#endif  // PHP_ORT_VISION_GD_ADAPTER_H
