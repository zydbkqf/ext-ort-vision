#include "decoder.h"

#include <cstring>

#include "jpeg_decoder.h"
#include "png_decoder.h"
#include "webp_decoder.h"
#include "gif_decoder.h"
#include "avif_decoder.h"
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
    if (length >= 12 && std::memcmp(bytes + 4, "ftyp", 4) == 0) {
        uint32_t boxSize = (static_cast<uint32_t>(bytes[0]) << 24) |
                           (static_cast<uint32_t>(bytes[1]) << 16) |
                           (static_cast<uint32_t>(bytes[2]) << 8) |
                           static_cast<uint32_t>(bytes[3]);
        if (boxSize < 12 || boxSize > length) {
            boxSize = static_cast<uint32_t>(length);
        }
        if (std::memcmp(bytes + 8, "avif", 4) == 0 ||
            std::memcmp(bytes + 8, "avis", 4) == 0) {
            out = ImageFormat::Avif;
            return true;
        }
        for (size_t o = 12; o + 4 <= boxSize; o += 4) {
            if (std::memcmp(bytes + o, "avif", 4) == 0 ||
                std::memcmp(bytes + o, "avis", 4) == 0) {
                out = ImageFormat::Avif;
                return true;
            }
        }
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
            throw DecodeError("unsupported image format (JPEG, PNG, WebP, GIF, AVIF)");
        }

        switch (format) {
            case ImageFormat::Jpeg: decodeJpeg(bytes, length, limits, out); break;
            case ImageFormat::Png: decodePng(bytes, length, limits, out); break;
            case ImageFormat::Webp: decodeWebp(bytes, length, limits, out); break;
            case ImageFormat::Gif: decodeGif(bytes, length, limits, out); break;
            case ImageFormat::Avif: decodeAvif(bytes, length, limits, out); break;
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

bool decodeFrames(const uint8_t *bytes, size_t length,
                  const DecodeLimits &limits,
                  std::vector<ImageBuffer> &frames, std::string &error) {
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
            throw DecodeError("unsupported image format (JPEG, PNG, WebP, GIF, AVIF)");
        }

        switch (format) {
            case ImageFormat::Webp: decodeWebpFrames(bytes, length, limits, frames); break;
            case ImageFormat::Gif: decodeGifFrames(bytes, length, limits, frames); break;
            default: {
                ImageBuffer buffer;
                if (!decodeImage(bytes, length, limits, buffer, error)) {
                    return false;
                }
                frames.push_back(std::move(buffer));
                break;
            }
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
