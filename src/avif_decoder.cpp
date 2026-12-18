#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include "avif_decoder.h"

#if defined(HAVE_AVIF)

#include <cstring>
#include <string>

#include <avif/avif.h>

#include "exif_orientation.h"
#include "vision_error.h"

namespace ortv {

namespace {

/* Owns the libavif decoder handle and releases it on unwind. */
struct AvifDecoderGuard {
    avifDecoder *decoder;

    ~AvifDecoderGuard() {
        if (decoder != nullptr) {
            avifDecoderDestroy(decoder);
        }
    }

    AvifDecoderGuard(const AvifDecoderGuard &) = delete;
    AvifDecoderGuard &operator=(const AvifDecoderGuard &) = delete;
};

/* Releases the avifRGBImage pixel buffer allocated by avifRGBImageAllocatePixels. */
struct AvifRgbGuard {
    avifRGBImage *rgb;

    ~AvifRgbGuard() {
        if (rgb != nullptr) {
            avifRGBImageFreePixels(rgb);
        }
    }

    AvifRgbGuard(const AvifRgbGuard &) = delete;
    AvifRgbGuard &operator=(const AvifRgbGuard &) = delete;
};

/* Read the orientation tag from the AVIF Exif payload.  Some writers prefix the
 * TIFF blob with the "Exif\0\0" signature, others do not. */
int avifOrientation(const avifRWData &exif) noexcept {
    if (exif.data == nullptr || exif.size == 0) {
        return 1;
    }
    int parsed;
    if (exif.size >= 6 && std::memcmp(exif.data, "Exif\0\0", 6) == 0) {
        parsed = parseExifOrientation(exif.data + 6, exif.size - 6);
    } else {
        parsed = parseTiffOrientation(exif.data, exif.size);
    }
    return parsed != 0 ? parsed : 1;
}

}  // namespace

void decodeAvif(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out) {
    avifDecoder *decoder = avifDecoderCreate();
    if (decoder == nullptr) {
        throw DecodeError("AVIF: decoder creation failed");
    }
    AvifDecoderGuard decoderGuard{decoder};

    avifResult res = avifDecoderSetIOMemory(decoder, bytes, length);
    if (res != AVIF_RESULT_OK) {
        throw DecodeError(std::string("AVIF: ") + avifResultToString(res));
    }
    res = avifDecoderParse(decoder);
    if (res != AVIF_RESULT_OK) {
        throw DecodeError(std::string("AVIF: ") + avifResultToString(res));
    }

    /* The outer container pre-populates width/height before AV1 decode; gate
     * the pixel budget here so an oversized payload fails before the expensive
     * NextImage decode. */
    const avifImage *meta = decoder->image;
    if (meta == nullptr || meta->width == 0 || meta->height == 0) {
        throw DecodeError("AVIF: invalid image size");
    }
    out.allocate(static_cast<int32_t>(meta->width),
                 static_cast<int32_t>(meta->height), limits, "AVIF");

    res = avifDecoderNextImage(decoder);
    if (res != AVIF_RESULT_OK) {
        throw DecodeError(std::string("AVIF: ") + avifResultToString(res));
    }

    const avifImage *image = decoder->image;

    avifRGBImage rgb;
    avifRGBImageSetDefaults(&rgb, image);
    rgb.format = AVIF_RGB_FORMAT_RGBA;
    rgb.depth = 8;
    res = avifRGBImageAllocatePixels(&rgb);
    if (res != AVIF_RESULT_OK) {
        throw DecodeError(std::string("AVIF: ") + avifResultToString(res));
    }
    AvifRgbGuard rgbGuard{&rgb};

    res = avifImageYUVToRGB(image, &rgb);
    if (res != AVIF_RESULT_OK) {
        throw DecodeError(std::string("AVIF: ") + avifResultToString(res));
    }

    for (uint32_t y = 0; y < rgb.height; ++y) {
        uint8_t *dst = out.pixelAt(0, static_cast<int32_t>(y));
        const uint8_t *src = rgb.pixels + static_cast<size_t>(y) * rgb.rowBytes;
        for (uint32_t x = 0; x < rgb.width; ++x) {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            compositeBlack(dst[0], dst[1], dst[2], src[3]);
            dst += 3;
            src += 4;
        }
    }

    applyOrientation(out, avifOrientation(image->exif));
}

bool avifDecoderAvailable() {
    return true;
}

}  // namespace ortv

#else

#include "vision_error.h"

namespace ortv {

void decodeAvif(const uint8_t *, size_t, const DecodeLimits &, ImageBuffer &) {
    throw DecodeError("AVIF decoder unavailable: built without AVIF support");
}

bool avifDecoderAvailable() {
    return false;
}

}  // namespace ortv

#endif
