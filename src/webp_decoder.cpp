#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include "webp_decoder.h"

#if defined(HAVE_WEBP)

#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include <webp/decode.h>
#include <webp/demux.h>

#include "exif_orientation.h"
#include "vision_error.h"

namespace ortv {

namespace {

/* Read the orientation tag out of the WebP EXIF chunk.  RIFF chunks start at
 * offset 12; each holds a 4CC, a little-endian size, a padded payload.  Some
 * writers prefix the TIFF blob with the "Exif\0\0" signature, others do not. */
int webpOrientation(const uint8_t *bytes, size_t size) noexcept {
    if (size < 12) {
        return 1;
    }
    size_t offset = 12;
    while (offset + 8 <= size) {
        const uint32_t chunkSize =
            (static_cast<uint32_t>(bytes[offset + 7]) << 24) |
            (static_cast<uint32_t>(bytes[offset + 6]) << 16) |
            (static_cast<uint32_t>(bytes[offset + 5]) << 8) |
            static_cast<uint32_t>(bytes[offset + 4]);
        const size_t payloadOff = offset + 8;
        if (chunkSize > size - payloadOff) {
            return 1;
        }
        if (std::memcmp(bytes + offset, "EXIF", 4) == 0) {
            const uint8_t *payload = bytes + payloadOff;
            int parsed;
            if (chunkSize >= 6 && std::memcmp(payload, "Exif\0\0", 6) == 0) {
                parsed = parseExifOrientation(payload + 6, chunkSize - 6);
            } else {
                parsed = parseTiffOrientation(payload, chunkSize);
            }
            return parsed != 0 ? parsed : 1;
        }
        offset = payloadOff + chunkSize + (chunkSize & 1u);
    }
    return 1;
}

}  // namespace

void decodeWebp(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out) {
    int width = 0;
    int height = 0;
    if (WebPGetInfo(bytes, length, &width, &height) == 0 || width <= 0 ||
        height <= 0) {
        throw DecodeError("WebP: no usable frame header");
    }

    out.allocate(width, height, limits, "WebP");

    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (pixels > std::numeric_limits<size_t>::max() / 4) {
        throw DecodeError("WebP: pixel buffer overflows size_t");
    }
    const size_t rgbaBytes = pixels * 4;
    uint8_t *rgba = static_cast<uint8_t *>(std::malloc(rgbaBytes));
    if (rgba == nullptr) {
        throw DecodeError("out of memory allocating WebP frame");
    }

    uint8_t *decoded = WebPDecodeRGBAInto(bytes, length, rgba, rgbaBytes, width * 4);
    if (decoded == nullptr) {
        std::free(rgba);
        throw DecodeError("WebP: bitstream rejected");
    }

    for (int32_t y = 0; y < height; ++y) {
        uint8_t *dst = out.pixelAt(0, y);
        const uint8_t *src = rgba + static_cast<size_t>(y) * width * 4;
        for (int32_t x = 0; x < width; ++x) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            compositeBlack(dst[0], dst[1], dst[2], src[3]);
            dst += 3;
            src += 4;
        }
    }

    std::free(rgba);
    rgba = nullptr;

    applyOrientation(out, webpOrientation(bytes, length));
}

bool webpDecoderAvailable() {
    return true;
}

void decodeWebpFrames(const uint8_t *bytes, size_t length,
                      const DecodeLimits &limits,
                      std::vector<ImageBuffer> &frames) {
    WebPData data;
    data.bytes = bytes;
    data.size = length;

    WebPAnimDecoderOptions opts;
    if (!WebPAnimDecoderOptionsInit(&opts)) {
        throw DecodeError("WebP: animation options init failed");
    }
    WebPAnimDecoder *dec = WebPAnimDecoderNew(&data, &opts);
    if (dec == nullptr) {
        throw DecodeError("WebP: could not open animation");
    }

    struct AnimGuard {
        WebPAnimDecoder *dec;
        ~AnimGuard() { WebPAnimDecoderDelete(dec); }
    } guard{dec};

    WebPAnimInfo info;
    if (!WebPAnimDecoderGetInfo(dec, &info)) {
        throw DecodeError("WebP: animation header rejected");
    }
    if (info.canvas_width == 0 || info.canvas_height == 0) {
        throw DecodeError("WebP: invalid canvas size");
    }

    while (WebPAnimDecoderHasMoreFrames(dec)) {
        uint8_t *buf = nullptr;
        int timestamp = 0;
        if (!WebPAnimDecoderGetNext(dec, &buf, &timestamp) || buf == nullptr) {
            throw DecodeError("WebP: frame decode failed");
        }

        ImageBuffer frame;
        frame.allocate(static_cast<int32_t>(info.canvas_width),
                       static_cast<int32_t>(info.canvas_height), limits,
                       "WebP");
        for (uint32_t y = 0; y < info.canvas_height; ++y) {
            uint8_t *dst = frame.pixelAt(0, static_cast<int32_t>(y));
            const uint8_t *src =
                buf + static_cast<size_t>(y) * info.canvas_width * 4;
            for (uint32_t x = 0; x < info.canvas_width; ++x) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                compositeBlack(dst[0], dst[1], dst[2], src[3]);
                dst += 3;
                src += 4;
            }
        }
        frames.push_back(std::move(frame));
    }

    if (frames.empty()) {
        throw DecodeError("WebP: no usable frame");
    }
}

}  // namespace ortv

#else

#include "vision_error.h"

namespace ortv {

void decodeWebp(const uint8_t *, size_t, const DecodeLimits &, ImageBuffer &) {
    throw DecodeError("WebP decoder unavailable: built without WebP support");
}

void decodeWebpFrames(const uint8_t *, size_t, const DecodeLimits &,
                      std::vector<ImageBuffer> &) {
    throw DecodeError("WebP decoder unavailable: built without WebP support");
}

bool webpDecoderAvailable() {
    return false;
}

}  // namespace ortv

#endif
