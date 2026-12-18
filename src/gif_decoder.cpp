#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include "gif_decoder.h"

#if defined(HAVE_GIF)

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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

/* Releases the GifFileType on unwind; the low-level API owns no SavedImages. */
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

/* Consume an extension record.  A graphics control extension updates the
 * transparent index (block[4], when packed bit 0 is set); any other extension
 * leaves the previous GCE transparency state untouched, because it still applies
 * to the upcoming frame. */
void consumeExtension(GifFileType *gif, int &transparent) {
    int extCode = 0;
    GifByteType *block = nullptr;
    if (DGifGetExtension(gif, &extCode, &block) != GIF_OK) {
        return;
    }
    if (extCode == GRAPHICS_EXT_FUNC_CODE && block != nullptr &&
        block[0] == 4) {
        transparent = (block[1] & 0x01) != 0 ? block[4]
                                            : NO_TRANSPARENT_COLOR;
    }
    while (DGifGetExtensionNext(gif, &block) == GIF_OK && block != nullptr) {
        /* consume remaining sub-blocks */
    }
}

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

    /* Budget gate on the logical canvas before any LZW pixel decode.  The
     * first frame may be a sub-rectangle offset inside this canvas; the
     * buffer is sized to the full logical screen. */
    const int32_t canvasW = gif->SWidth;
    const int32_t canvasH = gif->SHeight;
    out.allocate(canvasW, canvasH, limits, "GIF");

    uint8_t bgR = 0, bgG = 0, bgB = 0;
    if (gif->SColorMap != nullptr &&
        gif->SBackGroundColor >= 0 &&
        gif->SBackGroundColor < gif->SColorMap->ColorCount) {
        const GifColorType &bg =
            gif->SColorMap->Colors[gif->SBackGroundColor];
        bgR = bg.Red;
        bgG = bg.Green;
        bgB = bg.Blue;
    }
    for (int32_t y = 0; y < canvasH; ++y) {
        for (int32_t x = 0; x < canvasW; ++x) {
            uint8_t *dst = out.pixelAt(x, y);
            dst[0] = bgR;
            dst[1] = bgG;
            dst[2] = bgB;
        }
    }

    int transparent = NO_TRANSPARENT_COLOR;
    bool gotFrame = false;

    GifRecordType record;
    while (DGifGetRecordType(gif, &record) == GIF_OK) {
        if (record == TERMINATE_RECORD_TYPE) {
            break;
        }
        if (record == EXTENSION_RECORD_TYPE) {
            consumeExtension(gif, transparent);
            continue;
        }
        if (record != IMAGE_DESC_RECORD_TYPE) {
            continue;
        }
        if (DGifGetImageDesc(gif) != GIF_OK) {
            throw DecodeError("GIF: bad image descriptor");
        }

        const GifImageDesc &frame = gif->Image;
        /* A frame descriptor need not match the logical canvas; gate its own
         * dimension and pixel budget before allocating per-frame row storage. */
        ImageBuffer::checkLimits(static_cast<int32_t>(frame.Width),
                                 static_cast<int32_t>(frame.Height), limits,
                                 "GIF frame");
        ColorMapObject *colormap =
            frame.ColorMap != nullptr ? frame.ColorMap : gif->SColorMap;
        if (colormap == nullptr || colormap->ColorCount <= 0) {
            throw DecodeError("GIF: no colormap");
        }

        std::vector<int> realRow(static_cast<size_t>(frame.Height));
        if (frame.Interlace) {
            static constexpr int offsets[4] = {0, 4, 2, 1};
            static constexpr int jumps[4] = {8, 8, 4, 2};

            int32_t encoded = 0;
            for (int pass = 0; pass < 4; ++pass) {
                for (int32_t row = offsets[pass]; row < frame.Height;
                     row += jumps[pass]) {
                    realRow[static_cast<size_t>(encoded++)] = row;
                }
            }
        } else {
            for (int32_t i = 0; i < frame.Height; ++i) {
                realRow[static_cast<size_t>(i)] = i;
            }
        }

        std::vector<GifPixelType> row(static_cast<size_t>(frame.Width));
        for (int32_t fy = 0; fy < frame.Height; ++fy) {
            if (DGifGetLine(gif, row.data(), frame.Width) != GIF_OK) {
                throw DecodeError("GIF: pixel decode failed");
            }
            const int32_t dy = frame.Top + realRow[static_cast<size_t>(fy)];
            if (dy < 0 || dy >= canvasH) {
                continue;
            }
            for (int32_t fx = 0; fx < frame.Width; ++fx) {
                const int32_t dx = frame.Left + fx;
                if (dx < 0 || dx >= canvasW) {
                    continue;
                }
                const int index = row[static_cast<size_t>(fx)];
                if (index < 0 || index >= colormap->ColorCount) {
                    throw DecodeError("GIF: colormap index out of range");
                }
                uint8_t *dst = out.pixelAt(dx, dy);
                if (transparent != NO_TRANSPARENT_COLOR &&
                    index == transparent) {
                    dst[0] = dst[1] = dst[2] = 0;
                } else {
                    const GifColorType &c = colormap->Colors[index];
                    dst[0] = c.Red;
                    dst[1] = c.Green;
                    dst[2] = c.Blue;
                }
            }
        }
        gotFrame = true;
        break;  // first frame only; remaining animation is not decoded
    }

    if (!gotFrame) {
        throw DecodeError("GIF: no image frame");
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
