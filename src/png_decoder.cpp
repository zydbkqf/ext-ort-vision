#include "png_decoder.h"

#include <csetjmp>
#include <cstring>
#include <string>
#include <vector>

#include <png.h>

#include "exif_orientation.h"
#include "vision_error.h"

namespace ortv {

namespace {

struct PngReader {
    const uint8_t *data;
    size_t remaining;
};

struct PngError {
    std::string message;
};

void pngErrorFn(png_structrp png, png_const_charp message) {
    auto *perr = static_cast<PngError *>(png_get_error_ptr(png));
    perr->message = message;
    longjmp(png_jmpbuf(png), 1);
}

void pngReadFn(png_structrp png, png_bytep out, png_size_t count) {
    auto *reader = static_cast<PngReader *>(png_get_io_ptr(png));
    if (count > reader->remaining) {
        png_error(png, "truncated PNG data");
    }
    std::memcpy(out, reader->data, count);
    reader->data += count;
    reader->remaining -= count;
}

}  // namespace

void decodePng(const uint8_t *bytes, size_t length,
               const DecodeLimits &limits, ImageBuffer &out) {
    png_structrp png = png_create_read_struct(
        PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (png == nullptr) {
        throw DecodeError("png: could not allocate read struct");
    }
    png_infop info = png_create_info_struct(png);
    if (info == nullptr) {
        png_destroy_read_struct(&png, nullptr, nullptr);
        throw DecodeError("png: could not allocate info struct");
    }

    PngReader reader{bytes, length};
    PngError perr;
    png_set_error_fn(png, &perr, pngErrorFn, nullptr);

    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        throw DecodeError("PNG decode failed: " + perr.message);
    }

    png_set_read_fn(png, &reader, pngReadFn);

    /* Palette -> RGB, gray -> RGB, tRNS -> alpha; keep only the high 8 bits
     * of 16-bit samples (v1 truncation, see design §6.2). */
    png_set_expand(png);
    png_set_palette_to_rgb(png);
    png_set_gray_to_rgb(png);
    png_set_tRNS_to_alpha(png);
    png_set_strip_16(png);

    png_read_info(png, info);

    /* The eXIf chunk carries a raw TIFF blob; read the Orientation tag like
     * the JPEG APP1 path, then apply the transform after the rows are decoded. */
    int orientation = 1;
    png_uint_32 exifNum = 0;
    png_bytep exifData = nullptr;
    if ((png_get_eXIf_1(png, info, &exifNum, &exifData) & PNG_INFO_eXIf) &&
        exifData != nullptr) {
        const int parsed = parseTiffOrientation(exifData, exifNum);
        if (parsed != 0) {
            orientation = parsed;
        }
    }

    const int32_t width = static_cast<int32_t>(png_get_image_width(png, info));
    const int32_t height = static_cast<int32_t>(png_get_image_height(png, info));
    const int colorType = png_get_color_type(png, info);

    /* After palette/gray expansion the sample layout is RGB (+alpha).  The
     * transformed channel count is derived from the original color type and the
     * tRNS chunk; png_get_channels() reports the pre-transform layout. */
    bool hasAlpha = (colorType & PNG_COLOR_MASK_ALPHA) != 0;
    if (!hasAlpha) {
        png_bytep trnsTable = nullptr;
        int trnsCount = 0;
        png_color_16p trnsColor = nullptr;
        if (png_get_tRNS(png, info, &trnsTable, &trnsCount, &trnsColor) &
            PNG_INFO_tRNS) {
            hasAlpha = true;
        }
    }
    const int channels = hasAlpha ? 4 : 3;

    out.allocate(width, height, limits, "PNG");

    std::vector<uint8_t> row(static_cast<size_t>(width) * channels);
    png_bytep rowPointer = row.data();

    for (int32_t y = 0; y < height; ++y) {
        png_read_rows(png, &rowPointer, nullptr, 1);
        uint8_t *dst = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t *src = row.data() + static_cast<size_t>(x) * channels;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            if (channels == 4) {
                compositeBlack(dst[0], dst[1], dst[2], src[3]);
            }
            dst += 3;
        }
    }

    png_read_end(png, info);
    png_destroy_read_struct(&png, &info, nullptr);

    applyOrientation(out, orientation);
}

}  // namespace ortv
