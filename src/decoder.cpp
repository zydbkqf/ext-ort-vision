#include "decoder.h"

#include <cstring>

#include "jpeg_decoder.h"
#include "png_decoder.h"
#include "webp_decoder.h"
#include "gif_decoder.h"
#include "vision_error.h"

namespace ortv {

bool sniffFormat(const uint8_t *bytes, size_t length, ImageFormat &out) {
    if (length >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 &&
        bytes[2] == 0xFF) {
        out = ImageFormat::Jpeg;
        return true;
    }
    static const uint8_t pngSignature[8] = {
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    if (length >= 8 && std::memcmp(bytes, pngSignature, 8) == 0) {
        out = ImageFormat::Png;
        return true;
    }
    if (length >= 12 && std::memcmp(bytes, "RIFF", 4) == 0 &&
        std::memcmp(bytes + 8, "WEBP", 4) == 0) {
        out = ImageFormat::Webp;
        return true;
    }
    if (length >= 6 && (std::memcmp(bytes, "GIF87a", 6) == 0 ||
                        std::memcmp(bytes, "GIF89a", 6) == 0)) {
        out = ImageFormat::Gif;
        return true;
    }
    return false;
}

bool decodeImage(const uint8_t *bytes, size_t length,
                 const DecodeLimits &limits, ImageBuffer &out,
                 std::string &error) {
    try {
        if (length == 0) {
            throw DecodeError("empty image buffer");
        }
        if (length > limits.maxCompressedBytes) {
            throw DecodeError("compressed image exceeds " +
                              std::to_string(limits.maxCompressedBytes) +
                              " bytes");
        }

        ImageFormat format;
        if (!sniffFormat(bytes, length, format)) {
            throw DecodeError("unsupported image format (JPEG, PNG, WebP, GIF)");
        }

        switch (format) {
            case ImageFormat::Jpeg: decodeJpeg(bytes, length, limits, out); break;
            case ImageFormat::Png: decodePng(bytes, length, limits, out); break;
            case ImageFormat::Webp: decodeWebp(bytes, length, limits, out); break;
            case ImageFormat::Gif: decodeGif(bytes, length, limits, out); break;
        }
        return true;
    } catch (const DecodeError &e) {
        error = e.what();
        return false;
    } catch (const std::exception &e) {
        error = std::string("decode failure: ") + e.what();
        return false;
    }
}

}  // namespace ortv
