#include "png_decoder.h"

#include <csetjmp>
#include <cstdlib>
#include <cstring>
#include <string>

#include <png.h>

#include "exif_orientation.h"
#include "vision_error.h"

namespace ortv {

namespace {

struct PngReader {
    const uint8_t *data;
    size_t remaining;
};

/*
 * POD-only longjmp context: the fixed error buffer and the malloc'd scanline
 * row are released on the error path before libpng longjmps, so no
 * std::string / std::vector destructor is skipped across the jump.
 */
struct PngError {
    char message[512];
    png_bytep row;
};

void pngErrorFn(png_structrp png, png_const_charp message) {
    auto *perr = static_cast<PngError *>(png_get_error_ptr(png));
    std::strncpy(perr->message, message, sizeof(perr->message) - 1);
    perr->message[sizeof(perr->message) - 1] = '\0';
    if (perr->row != nullptr) {
        std::free(perr->row);
        perr->row = nullptr;
    }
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
    perr.row = nullptr;
    png_set_error_fn(png, &perr, pngErrorFn, nullptr);

    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        throw DecodeError("PNG decode failed: " + std::string(perr.message));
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

    perr.row = static_cast<png_bytep>(
        std::malloc(static_cast<size_t>(width) * channels * sizeof(png_byte)));
    if (perr.row == nullptr) {
        png_destroy_read_struct(&png, &info, nullptr);
        throw DecodeError("out of memory allocating PNG scanline");
    }
    png_bytep rowPointer = perr.row;

    for (int32_t y = 0; y < height; ++y) {
        png_read_rows(png, &rowPointer, nullptr, 1);
        uint8_t *dst = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t *src = perr.row + static_cast<size_t>(x) * channels;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            if (channels == 4) {
                compositeBlack(dst[0], dst[1], dst[2], src[3]);
            }
            dst += 3;
        }
    }

    std::free(perr.row);
    perr.row = nullptr;
    png_read_end(png, info);
    png_destroy_read_struct(&png, &info, nullptr);

    applyOrientation(out, orientation);
}

}  // namespace ortv
