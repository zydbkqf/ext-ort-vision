#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "gd_adapter.h"

#include <cstring>

#include "vision_error.h"

#ifdef HAVE_ORT_VISION_GD
extern "C" {
#include "ext/gd/libgd/gd.h"
}
/* The accessor lives in the loaded GD module; php_gd.h only exposes its
 * prototype under the GD build flags, so declare it here. */
extern "C" gdImagePtr php_gd_libgdimageptr_from_zval_p(zval *zp);
#endif

namespace ortv {

bool gdAdapterAvailable() {
#ifdef HAVE_ORT_VISION_GD
    return true;
#else
    return false;
#endif
}

#ifdef HAVE_ORT_VISION_GD
/* GD stores alpha as 0..127 where 0 is opaque and 127 fully transparent;
 * the unified buffer uses 0..255 where 255 is opaque and 0 transparent. */
static uint8_t gdAlphaToUnified(int a7) {
    if (a7 < 0) a7 = 0;
    if (a7 > 127) a7 = 127;
    return static_cast<uint8_t>((127 - a7) * 255 / 127);
}
#endif

void decodeFromGd(zval *gdObject, const DecodeLimits &limits, ImageBuffer &out) {
#ifdef HAVE_ORT_VISION_GD
    if (Z_TYPE_P(gdObject) != IS_OBJECT) {
        throw DecodeError("value is not a GD image");
    }
    zend_class_entry *ce = Z_OBJCE_P(gdObject);
    if (ce->name == nullptr || std::strcmp(ZSTR_VAL(ce->name), "GdImage") != 0) {
        throw DecodeError("value is not a GD image");
    }

    gdImagePtr im = php_gd_libgdimageptr_from_zval_p(gdObject);
    if (im == nullptr) {
        throw DecodeError("value is not a GD image");
    }

    int32_t w = im->sx;
    int32_t h = im->sy;
    out.allocate(w, h, limits, "GD image");

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int r = 0, g = 0, b = 0, a7 = 0;

            if (im->trueColor) {
                int c = im->tpixels[y][x];
                a7 = gdTrueColorGetAlpha(c);
                r = gdTrueColorGetRed(c);
                g = gdTrueColorGetGreen(c);
                b = gdTrueColorGetBlue(c);
            } else {
                int idx = im->pixels[y][x];
                if (idx < 0 || idx >= im->colorsTotal) {
                    throw DecodeError("GD palette index out of range");
                }
                r = im->red[idx];
                g = im->green[idx];
                b = im->blue[idx];
                a7 = im->alpha[idx];
            }

            uint8_t alpha = gdAlphaToUnified(a7);
            uint8_t rr = static_cast<uint8_t>(r);
            uint8_t gg = static_cast<uint8_t>(g);
            uint8_t bb = static_cast<uint8_t>(b);
            compositeBlack(rr, gg, bb, alpha);

            uint8_t *dst = out.pixelAt(x, y);
            dst[0] = rr;
            dst[1] = gg;
            dst[2] = bb;
        }
    }
#else
    throw DecodeError("GD adapter was not built into this extension");
#endif
}

}  // namespace ortv
