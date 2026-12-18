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
 * Heap-allocated, POD-only session.  Every value the libjpeg error_exit path
 * touches lives here, so the longjmp target only reaches POD memory: between
 * setjmp and a libjpeg call that may longjmp there is no nontrivial C++
 * automatic object.  The outer guard releases the decompressor on a normal
 * C++ unwind; the setjmp branch releases it explicitly on a longjmp.
 */
struct JpegSession {
    jpeg_decompress_struct cinfo;
    jpeg_error_mgr err;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
    JSAMPLE *row;
    bool created;
};

void jpegErrorExit(j_common_ptr cinfo) {
    auto *sess = static_cast<JpegSession *>(cinfo->client_data);
    (*sess->err.format_message)(cinfo, sess->message);
    if (sess->row != nullptr) {
        std::free(sess->row);
        sess->row = nullptr;
    }
    longjmp(sess->jump, 1);
}

/* Expected decode rejections must not print to stderr; the failure message is
 * formatted into `sess->message` by error_exit. */
void jpegSuppressMessage(j_common_ptr /*cinfo*/) {
}

/*
 * Shared longjmp-branch teardown.  jpeg-turbo guards a not-yet-live memory
 * manager (`mem == NULL`, set before jinit_memory_mgr) and zero-inits its pool
 * lists before any allocation, so destroying a partially created decompressor
 * is safe and reclaims the pools allocated before the create failure.  Do not
 * gate this on `created`: a failure inside jpeg_create_decompress must still
 * be torn down.
 */
void jpegSessionTearDown(JpegSession *sess) {
    jpeg_destroy_decompress(&sess->cinfo);
    sess->created = false;
}

/*
 * POD-only locals.  All mutable decoder state lives in `sess`; references to
 * `out`/`limits` are borrowed and not owned here.  Returns 0 on success,
 * nonzero on a libjpeg failure (message filled in `sess`).
 */
int jpegSessionRun(JpegSession *sess, const uint8_t *bytes, size_t length,
                   const DecodeLimits &limits, ImageBuffer &out,
                   int &orientation) {
    sess->cinfo.err = jpeg_std_error(&sess->err);
    sess->err.error_exit = jpegErrorExit;
    sess->err.output_message = jpegSuppressMessage;
    sess->cinfo.client_data = sess;

    if (setjmp(sess->jump)) {
        jpegSessionTearDown(sess);
        return 1;
    }

    jpeg_create_decompress(&sess->cinfo);
    sess->created = true;

    /* Keep the APP1 (EXIF) segment so the orientation tag can be read. */
    jpeg_save_markers(&sess->cinfo, JPEG_APP0 + 1, 0xFFFF);
    jpeg_mem_src(&sess->cinfo, bytes, static_cast<unsigned long>(length));

    if (jpeg_read_header(&sess->cinfo, TRUE) != JPEG_HEADER_OK) {
        throw DecodeError("not a valid JPEG header");
    }

    if (sess->cinfo.jpeg_color_space == JCS_CMYK ||
        sess->cinfo.jpeg_color_space == JCS_YCCK) {
        throw DecodeError("CMYK / YCCK JPEG is not supported by v1");
    }

    /* Gate the budget before jpeg_start_decompress: a progressive JPEG allocates
     * the full coefficient virtual array there, before any pixel row is staged. */
    ImageBuffer::checkLimits(
        static_cast<int32_t>(sess->cinfo.image_width),
        static_cast<int32_t>(sess->cinfo.image_height),
        limits, "JPEG");

    orientation = 1;
    for (jpeg_marker_struct *marker = sess->cinfo.marker_list;
         marker != nullptr; marker = marker->next) {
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

    const bool gray = (sess->cinfo.jpeg_color_space == JCS_GRAYSCALE);
    sess->cinfo.out_color_space = gray ? JCS_GRAYSCALE : JCS_RGB;

    jpeg_start_decompress(&sess->cinfo);

    const int32_t width = static_cast<int32_t>(sess->cinfo.output_width);
    const int32_t height = static_cast<int32_t>(sess->cinfo.output_height);
    out.allocate(width, height, limits, "JPEG");

    const int srcChannels = gray ? 1 : 3;
    sess->row = static_cast<JSAMPLE *>(
        std::malloc(static_cast<size_t>(width) * srcChannels * sizeof(JSAMPLE)));
    if (sess->row == nullptr) {
        throw DecodeError("out of memory allocating JPEG scanline");
    }
    JSAMPROW rowPointer = sess->row;

    while (sess->cinfo.output_scanline < sess->cinfo.output_height) {
        const int32_t y = static_cast<int32_t>(sess->cinfo.output_scanline);
        jpeg_read_scanlines(&sess->cinfo, &rowPointer, 1);
        uint8_t *dst = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            if (gray) {
                const uint8_t v = static_cast<uint8_t>(sess->row[x]);
                dst[0] = dst[1] = dst[2] = v;
            } else {
                dst[0] = static_cast<uint8_t>(sess->row[3 * x]);
                dst[1] = static_cast<uint8_t>(sess->row[3 * x + 1]);
                dst[2] = static_cast<uint8_t>(sess->row[3 * x + 2]);
            }
            dst += 3;
        }
    }

    std::free(sess->row);
    sess->row = nullptr;
    jpeg_finish_decompress(&sess->cinfo);
    return 0;
}

/* Releases the decompressor on a normal C++ unwind; a longjmp path already
 * destroyed it and cleared `created`, so there is no double release. */
struct JpegSessionGuard {
    JpegSession *sess;

    ~JpegSessionGuard() {
        if (sess != nullptr) {
            if (sess->created) {
                jpeg_destroy_decompress(&sess->cinfo);
            }
            delete sess;
        }
    }

    JpegSessionGuard(const JpegSessionGuard &) = delete;
    JpegSessionGuard &operator=(const JpegSessionGuard &) = delete;
};

}  // namespace

#ifdef ORTV_TEST_JPEG_FAULT
bool jpegDecodeSimulateCreateFailure(bool afterCreate) {
    auto *sess = new JpegSession();
    sess->row = nullptr;
    sess->created = false;
    sess->cinfo.err = jpeg_std_error(&sess->err);
    sess->err.error_exit = jpegErrorExit;
    sess->err.output_message = jpegSuppressMessage;
    sess->cinfo.client_data = sess;

    if (setjmp(sess->jump)) {
        jpegSessionTearDown(sess);
        delete sess;
        return true;
    }

    if (afterCreate) {
        jpeg_create_decompress(&sess->cinfo);
        sess->created = true;
    }
    /* Mirror a libjpeg error_exit raised inside initialization, before any
     * scanline was staged: the longjmp target above owns the teardown. */
    longjmp(sess->jump, 1);
    return false;
}
#endif

void decodeJpeg(const uint8_t *bytes, size_t length,
                const DecodeLimits &limits, ImageBuffer &out) {
    auto *sess = new JpegSession();
    sess->row = nullptr;
    sess->created = false;
    JpegSessionGuard guard{sess};

    int orientation = 1;
    const int rc = jpegSessionRun(sess, bytes, length, limits, out, orientation);
    if (rc != 0) {
        throw DecodeError("JPEG decode failed: " + std::string(sess->message));
    }

    jpeg_destroy_decompress(&sess->cinfo);
    sess->created = false;
    applyOrientation(out, orientation);
}

}  // namespace ortv
