#include "jpeg_decoder.h"

#include <csetjmp>
#include <cstring>
#include <string>
#include <vector>

#include <jpeglib.h>
#include <setjmp.h>

#include "exif_orientation.h"
#include "vision_error.h"

namespace ortv {

namespace {

struct JpegError {
    jpeg_error_mgr pub;
    jmp_buf jump;
    std::string message;
};

void jpegErrorExit(j_common_ptr cinfo) {
    auto *err = reinterpret_cast<JpegError *>(cinfo->err);
    char buffer[JMSG_LENGTH_MAX];
    (*err->pub.format_message)(cinfo, buffer);
    err->message = buffer;
    longjmp(err->jump, 1);
}

}  // namespace

void decodeJpeg(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out) {
    jpeg_decompress_struct cinfo;
    JpegError jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;

    jpeg_create_decompress(&cinfo);

    if (setjmp(jerr.jump)) {
        jpeg_destroy_decompress(&cinfo);
        throw DecodeError("JPEG decode failed: " + jerr.message);
    }

    /* Keep the APP1 (EXIF) segment so the orientation tag can be read. */
    jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
    jpeg_mem_src(&cinfo, bytes, static_cast<unsigned long>(length));

    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        throw DecodeError("not a valid JPEG header");
    }

    if (cinfo.jpeg_color_space == JCS_CMYK ||
        cinfo.jpeg_color_space == JCS_YCCK) {
        jpeg_destroy_decompress(&cinfo);
        throw DecodeError("CMYK / YCCK JPEG is not supported by v1");
    }

    int orientation = 1;
    for (jpeg_marker_struct *marker = cinfo.marker_list; marker != nullptr;
         marker = marker->next) {
        if (marker->marker == JPEG_APP0 + 1) {
            orientation = parseExifOrientation(marker->data, marker->data_length);
            if (orientation != 0) {
                break;
            }
        }
    }
    if (orientation == 0) {
        orientation = 1;
    }

    const bool gray = (cinfo.jpeg_color_space == JCS_GRAYSCALE);
    cinfo.out_color_space = gray ? JCS_GRAYSCALE : JCS_RGB;

    jpeg_start_decompress(&cinfo);

    const int32_t width = static_cast<int32_t>(cinfo.output_width);
    const int32_t height = static_cast<int32_t>(cinfo.output_height);
    out.allocate(width, height, limits, "JPEG");

    const int srcChannels = gray ? 1 : 3;
    std::vector<JSAMPLE> row(static_cast<size_t>(width) * srcChannels);
    JSAMPROW rowPointer = row.data();

    while (cinfo.output_scanline < cinfo.output_height) {
        const int32_t y = static_cast<int32_t>(cinfo.output_scanline);
        jpeg_read_scanlines(&cinfo, &rowPointer, 1);
        uint8_t *dst = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            if (gray) {
                const uint8_t v = static_cast<uint8_t>(row[x]);
                dst[0] = dst[1] = dst[2] = v;
            } else {
                dst[0] = static_cast<uint8_t>(row[3 * x]);
                dst[1] = static_cast<uint8_t>(row[3 * x + 1]);
                dst[2] = static_cast<uint8_t>(row[3 * x + 2]);
            }
            dst += 3;
        }
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);

    applyOrientation(out, orientation);
}

}  // namespace ortv
