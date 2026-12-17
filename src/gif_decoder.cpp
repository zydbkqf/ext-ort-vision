#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include "gif_decoder.h"

#if defined(HAVE_GIF)

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include <gif_lib.h>

#include "vision_error.h"

namespace ortv {

namespace {

struct GifMemCtx {
    const uint8_t *data;
    size_t remaining;
};

/* Feed staged bytes to giflib through the memory input callback. */
int gifRead(GifFileType *gif, GifByteType *out, int requested) {
    auto *ctx = static_cast<GifMemCtx *>(gif->UserData);
    const int avail = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(requested), ctx->remaining));
    if (avail > 0) {
        std::memcpy(out, ctx->data, avail);
        ctx->data += avail;
        ctx->remaining -= avail;
    }
    return avail;
}

/* Releases the GifFileType and the Slurp-allocated SavedImages on unwind;
 * giflib owns those buffers after DGifSlurp. */
struct GifGuard {
    GifFileType *gif;

    ~GifGuard() {
        if (gif != nullptr) {
            int closeError = 0;
            DGifCloseFile(gif, &closeError);
        }
    }

    GifGuard(const GifGuard &) = delete;
    GifGuard &operator=(const GifGuard &) = delete;
};

}  // namespace

void decodeGif(const uint8_t *bytes, size_t length,
               const DecodeLimits &limits, ImageBuffer &out) {
    GifMemCtx ctx{bytes, length};
    int openError = 0;
    GifFileType *gif = DGifOpen(&ctx, gifRead, &openError);
    if (gif == nullptr) {
        throw DecodeError("GIF: could not open input");
    }
    GifGuard guard{gif};

    if (DGifSlurp(gif) != GIF_OK) {
        throw DecodeError("GIF: decode failed");
    }
    if (gif->ImageCount < 1) {
        throw DecodeError("GIF: no image frame");
    }

    SavedImage *frame = &gif->SavedImages[0];
    const int32_t width = frame->ImageDesc.Width;
    const int32_t height = frame->ImageDesc.Height;
    ColorMapObject *colormap =
        frame->ImageDesc.ColorMap != nullptr ? frame->ImageDesc.ColorMap
                                            : gif->SColorMap;
    if (colormap == nullptr || colormap->ColorCount <= 0) {
        throw DecodeError("GIF: no colormap");
    }

    out.allocate(width, height, limits, "GIF");

    GraphicsControlBlock gcb;
    int transparent = NO_TRANSPARENT_COLOR;
    if (DGifSavedExtensionToGCB(gif, 0, &gcb) == GIF_OK) {
        transparent = gcb.TransparentColor;
    }

    const GifByteType *raster = frame->RasterBits;
    for (int32_t y = 0; y < height; ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int32_t x = 0; x < width; ++x) {
            const int index = raster[row + static_cast<size_t>(x)];
            if (index < 0 || index >= colormap->ColorCount) {
                throw DecodeError("GIF: colormap index out of range");
            }
            uint8_t *dst = out.pixelAt(x, y);
            if (transparent != NO_TRANSPARENT_COLOR && index == transparent) {
                dst[0] = dst[1] = dst[2] = 0;
            } else {
                const GifColorType &c = colormap->Colors[index];
                dst[0] = c.Red;
                dst[1] = c.Green;
                dst[2] = c.Blue;
            }
        }
    }
}

bool gifDecoderAvailable() {
    return true;
}

}  // namespace ortv

#else

#include "vision_error.h"

namespace ortv {

void decodeGif(const uint8_t *, size_t, const DecodeLimits &, ImageBuffer &) {
    throw DecodeError("GIF decoder unavailable: built without GIF support");
}

bool gifDecoderAvailable() {
    return false;
}

}  // namespace ortv

#endif
