#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include "gd_adapter.h"

#if defined(HAVE_PHP_GD_HEADER)

#include <cstring>

#include "dl_sym.h"
#include "zend_hash.h"
#include "zend_modules.h"

extern "C" {
#include "ext/gd/libgd/gd.h"
}

#include "vision_error.h"

namespace ortv {

namespace {

constexpr const char *GD_MODULE_NAME = "gd";
constexpr const char *GD_ACCESSOR_SYMBOL = "php_gd_libgdimageptr_from_zval_p";

typedef gdImageStruct *(*gd_accessor_fn)(zval *);

/* Per-thread accessor cache, matching the core bridge: under ZTS each thread
 * resolves its own copy; under NTS thread_local adds no overhead. */
thread_local gd_accessor_fn g_accessor = nullptr;
thread_local bool g_resolved = false;

/* Resolve the GD accessor lazily, the same three-tier search the core bridge
 * uses: loaded module registry handle first, then the global symbol scope.
 * The adapter is always compiled in; availability reflects whether GD is
 * actually loaded and exports the accessor in this process. */
gd_accessor_fn resolveAccessor() {
    if (g_resolved) {
        return g_accessor;
    }
    g_accessor = nullptr;

    zend_module_entry *gd = static_cast<zend_module_entry *>(
        zend_hash_str_find_ptr(&module_registry, GD_MODULE_NAME,
                               std::strlen(GD_MODULE_NAME)));
    if (gd != nullptr && gd->handle != nullptr) {
        void *sym = resolveModuleSymbol(gd->handle, GD_ACCESSOR_SYMBOL);
        if (sym != nullptr) {
            g_accessor = reinterpret_cast<gd_accessor_fn>(sym);
        }
    }

    if (g_accessor == nullptr) {
        void *sym = resolveGlobalSymbol(GD_ACCESSOR_SYMBOL);
        if (sym != nullptr) {
            g_accessor = reinterpret_cast<gd_accessor_fn>(sym);
        }
    }

    /* A failed lookup is left unresolved so a later call retries; only a
     * successful resolution is cached. */
    g_resolved = (g_accessor != nullptr);
    return g_accessor;
}

/* GD stores alpha as 0..127 where 0 is opaque and 127 fully transparent;
 * the unified buffer uses 0..255 where 255 is opaque and 0 transparent. */
uint8_t gdAlphaToUnified(int a7) {
    if (a7 < 0) a7 = 0;
    if (a7 > 127) a7 = 127;
    return static_cast<uint8_t>((127 - a7) * 255 / 127);
}

}  // namespace

bool gdAdapterAvailable() {
    return resolveAccessor() != nullptr;
}

void decodeFromGd(zval *gdObject, const DecodeLimits &limits, ImageBuffer &out) {
    gd_accessor_fn accessor = resolveAccessor();
    if (accessor == nullptr) {
        throw DecodeError("GD adapter unavailable: GD extension is not loaded, or its internal image accessor is not exported in this build");
    }
    if (Z_TYPE_P(gdObject) != IS_OBJECT) {
        throw DecodeError("value is not a GD image");
    }
    zend_class_entry *ce = Z_OBJCE_P(gdObject);
    if (ce->name == nullptr ||
        std::strcmp(ZSTR_VAL(ce->name), "GdImage") != 0) {
        throw DecodeError("value is not a GD image");
    }

    gdImageStruct *im = accessor(gdObject);
    if (im == nullptr) {
        throw DecodeError("value is not a GD image");
    }

    int32_t w = im->sx;
    int32_t h = im->sy;
    out.allocate(w, h, limits, "GD image");

    const bool palette = !im->trueColor;
    if (palette && im->pixels == nullptr) {
        throw DecodeError("GD palette image has no pixel buffer");
    }
    if (!palette && im->tpixels == nullptr) {
        throw DecodeError("GD truecolor image has no pixel buffer");
    }

    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            int r = 0, g = 0, b = 0, a7 = 0;

            if (!palette) {
                int cpx = im->tpixels[y][x];
                a7 = gdTrueColorGetAlpha(cpx);
                r = gdTrueColorGetRed(cpx);
                g = gdTrueColorGetGreen(cpx);
                b = gdTrueColorGetBlue(cpx);
            } else {
                int idx = im->pixels[y][x];
                if (idx < 0 || idx >= im->colorsTotal || idx >= 256) {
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
}

}  // namespace ortv

#else

#include "vision_error.h"

namespace ortv {

/* Stub compiled when the PHP bundled GD development header is absent.  The
 * JPEG/PNG self-decode path does not depend on GD; fromGd reports unavailable. */
bool gdAdapterAvailable() {
    return false;
}

void decodeFromGd(zval *, const DecodeLimits &, ImageBuffer &) {
    throw DecodeError("GD adapter unavailable: built without GD development headers");
}

}  // namespace ortv

#endif
