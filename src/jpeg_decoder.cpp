#include "jpeg_decoder.h"

#include <csetjmp>
#include <cstdlib>
#include <string>

#include <jpeglib.h>
#include <setjmp.h>

#include "exif_orientation.h"
#include "vision_error.h"

namespace ortv {

namespace {

/*
 * Everything the libjpeg longjmp can reach must stay POD: the error buffer and
 * the malloc'd scanline row live in this struct so the error_exit path can
 * release them before control jumps back.  No std::string / std::vector
 * object is created between setjmp and a libjpeg call that may longjmp.
 */
struct JpegError {
    jpeg_error_mgr pub;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
    JSAMPLE *row;
};

void jpegErrorExit(j_common_ptr cinfo) {
    auto *err = reinterpret_cast<JpegError *>(cinfo->err);
    (*err->pub.format_message)(cinfo, err->message);
    if (err->row != nullptr) {
        std::free(err->row);
        err->row = nullptr;
    }
    longjmp(err->jump, 1);
}

/*
 * C++ exception cleanup only.  The guard is armed after the decompressor has
 * been created; its destructor releases it on a normal C++ unwind.  A libjpeg
 * longjmp does not run this destructor (it jumps over it), and the setjmp
 * handler destroys the decompressor itself when `created` is set.
 */
struct JpegDecompressGuard {
    jpeg_decompress_struct *cinfo;
    bool armed;

    ~JpegDecompressGuard() {
        if (armed) {
            jpeg_destroy_decompress(cinfo);
        }
    }

    JpegDecompressGuard(const JpegDecompressGuard &) = delete;
    JpegDecompressGuard &operator=(const JpegDecompressGuard &) = delete;
};

}  // namespace

void decodeJpeg(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out) {
    jpeg_decompress_struct cinfo;
    JpegError jerr;
    jerr.row = nullptr;
    bool created = false;
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;

    /* Establish the jump target before create_decompress: initialisation itself
     * can report an error through error_exit, at which point there is no valid
     * cinfo to destroy. */
    if (setjmp(jerr.jump)) {
        if (created) {
            jpeg_destroy_decompress(&cinfo);
        }
        throw DecodeError("JPEG decode failed: " + std::string(jerr.message));
    }

    jpeg_create_decompress(&cinfo);
    created = true;
    JpegDecompressGuard guard{&cinfo, true};

    /* Keep the APP1 (EXIF) segment so the orientation tag can be read. */
    jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
    jpeg_mem_src(&cinfo, bytes, static_cast<unsigned long>(length));

    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        throw DecodeError("not a valid JPEG header");
    }

    if (cinfo.jpeg_color_space == JCS_CMYK ||
        cinfo.jpeg_color_space == JCS_YCCK) {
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
    jerr.row = static_cast<JSAMPLE *>(
        std::malloc(static_cast<size_t>(width) * srcChannels * sizeof(JSAMPLE)));
    if (jerr.row == nullptr) {
        throw DecodeError("out of memory allocating JPEG scanline");
    }
    JSAMPROW rowPointer = jerr.row;

    while (cinfo.output_scanline < cinfo.output_height) {
        const int32_t y = static_cast<int32_t>(cinfo.output_scanline);
        jpeg_read_scanlines(&cinfo, &rowPointer, 1);
        uint8_t *dst = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            if (gray) {
                const uint8_t v = static_cast<uint8_t>(jerr.row[x]);
                dst[0] = dst[1] = dst[2] = v;
            } else {
                dst[0] = static_cast<uint8_t>(jerr.row[3 * x]);
                dst[1] = static_cast<uint8_t>(jerr.row[3 * x + 1]);
                dst[2] = static_cast<uint8_t>(jerr.row[3 * x + 2]);
            }
            dst += 3;
        }
    }

    std::free(jerr.row);
    jerr.row = nullptr;
    jpeg_finish_decompress(&cinfo);

    applyOrientation(out, orientation);
}

}  // namespace ortv
