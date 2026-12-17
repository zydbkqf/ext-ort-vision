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

void decodeGifFrames(const uint8_t *bytes, size_t length,
                     const DecodeLimits &limits,
                     std::vector<ImageBuffer> &frames) {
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

    const int32_t canvasW = gif->SWidth;
    const int32_t canvasH = gif->SHeight;
    if (canvasW <= 0 || canvasH <= 0) {
        throw DecodeError("GIF: invalid canvas size");
    }

    ImageBuffer canvas;
    canvas.allocate(canvasW, canvasH, limits, "GIF");
    std::memset(canvas.data.get(), 0, canvas.byteSize());

    for (int i = 0; i < gif->ImageCount; ++i) {
        SavedImage *frame = &gif->SavedImages[i];
        const int left = frame->ImageDesc.Left;
        const int top = frame->ImageDesc.Top;
        const int32_t fw = frame->ImageDesc.Width;
        const int32_t fh = frame->ImageDesc.Height;

        ColorMapObject *colormap =
            frame->ImageDesc.ColorMap != nullptr ? frame->ImageDesc.ColorMap
                                                : gif->SColorMap;
        if (colormap == nullptr || colormap->ColorCount <= 0) {
            throw DecodeError("GIF: no colormap");
        }

        GraphicsControlBlock gcb;
        int transparent = NO_TRANSPARENT_COLOR;
        int disposal = DISPOSAL_UNSPECIFIED;
        if (DGifSavedExtensionToGCB(gif, i, &gcb) == GIF_OK) {
            transparent = gcb.TransparentColor;
            disposal = gcb.DisposalMode;
        }

        const GifByteType *raster = frame->RasterBits;
        for (int32_t fy = 0; fy < fh; ++fy) {
            const int y = top + fy;
            if (y < 0 || y >= canvasH) {
                continue;
            }
            for (int32_t fx = 0; fx < fw; ++fx) {
                const int x = left + fx;
                if (x < 0 || x >= canvasW) {
                    continue;
                }
                const int index = raster[static_cast<size_t>(fy) * fw + fx];
                if (index < 0 || index >= colormap->ColorCount) {
                    throw DecodeError("GIF: colormap index out of range");
                }
                if (transparent != NO_TRANSPARENT_COLOR &&
                    index == transparent) {
                    continue;
                }
                const GifColorType &c = colormap->Colors[index];
                uint8_t *dst = canvas.pixelAt(x, y);
                dst[0] = c.Red;
                dst[1] = c.Green;
                dst[2] = c.Blue;
            }
        }

        // Restore-to-background (2) clears the painted rect to black.  v1
        // treats restore-to-previous (3) the same way; previous-canvas
        // rollback is not implemented.
        if (disposal == DISPOSE_BACKGROUND ||
            disposal == DISPOSE_PREVIOUS) {
            for (int32_t fy = 0; fy < fh; ++fy) {
                const int y = top + fy;
                if (y < 0 || y >= canvasH) {
                    continue;
                }
                for (int32_t fx = 0; fx < fw; ++fx) {
                    const int x = left + fx;
                    if (x < 0 || x >= canvasW) {
                        continue;
                    }
                    uint8_t *dst = canvas.pixelAt(x, y);
                    dst[0] = dst[1] = dst[2] = 0;
                }
            }
        }

        ImageBuffer copy;
        copy.allocate(canvasW, canvasH, limits, "GIF frame");
        std::memcpy(copy.data.get(), canvas.data.get(), canvas.byteSize());
        frames.push_back(std::move(copy));
    }
}

}  // namespace ortv

#else

#include "vision_error.h"

namespace ortv {

void decodeGif(const uint8_t *, size_t, const DecodeLimits &, ImageBuffer &) {
    throw DecodeError("GIF decoder unavailable: built without GIF support");
}

void decodeGifFrames(const uint8_t *, size_t, const DecodeLimits &,
                     std::vector<ImageBuffer> &) {
    throw DecodeError("GIF decoder unavailable: built without GIF support");
}

bool gifDecoderAvailable() {
    return false;
}

}  // namespace ortv

#endif
