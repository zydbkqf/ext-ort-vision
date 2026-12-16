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

/*
 * Heap-allocated, POD-only session.  Every value the libpng error path touches
 * lives here, so the longjmp target only reaches POD memory: between setjmp and
 * a libpng call that may longjmp there is no nontrivial C++ automatic object.
 * The outer guard releases the read/info structs on a normal C++ unwind; the
 * setjmp branch releases them explicitly on a longjmp.
 */
struct PngSession {
    png_structp png;
    png_infop info;
    jmp_buf jump;
    char message[512];
    png_bytep row;
    bool created;
    const uint8_t *data;
    size_t remaining;
};

void pngErrorFn(png_structrp png, png_const_charp message) {
    auto *sess = static_cast<PngSession *>(png_get_error_ptr(png));
    std::strncpy(sess->message, message, sizeof(sess->message) - 1);
    sess->message[sizeof(sess->message) - 1] = '\0';
    if (sess->row != nullptr) {
        std::free(sess->row);
        sess->row = nullptr;
    }
    longjmp(sess->jump, 1);
}

void pngReadFn(png_structrp png, png_bytep out, png_size_t count) {
    auto *sess = static_cast<PngSession *>(png_get_io_ptr(png));
    if (count > sess->remaining) {
        png_error(png, "truncated PNG data");
    }
    std::memcpy(out, sess->data, count);
    sess->data += count;
    sess->remaining -= count;
}

/*
 * POD-only locals.  All mutable decoder state lives in `sess`; references to
 * `out`/`limits` are borrowed and not owned here.  Returns 0 on success,
 * nonzero on a libpng failure (message filled in `sess`).
 */
int pngSessionRun(PngSession *sess, const DecodeLimits &limits, ImageBuffer &out,
                  int &orientation) {
    sess->png = png_create_read_struct(
        PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (sess->png == nullptr) {
        std::strncpy(sess->message, "png: could not allocate read struct",
                     sizeof(sess->message) - 1);
        sess->message[sizeof(sess->message) - 1] = '\0';
        return 2;
    }
    png_set_error_fn(sess->png, sess, pngErrorFn, nullptr);

    if (setjmp(sess->jump)) {
        if (sess->created) {
            png_destroy_read_struct(&sess->png, &sess->info, nullptr);
            sess->created = false;
        }
        return 1;
    }

    sess->info = png_create_info_struct(sess->png);
    if (sess->info == nullptr) {
        png_destroy_read_struct(&sess->png, nullptr, nullptr);
        sess->png = nullptr;
        std::strncpy(sess->message, "png: could not allocate info struct",
                     sizeof(sess->message) - 1);
        sess->message[sizeof(sess->message) - 1] = '\0';
        return 2;
    }
    sess->created = true;

    png_set_read_fn(sess->png, sess, pngReadFn);

    /* Palette -> RGB, gray -> RGB, tRNS -> alpha; keep only the high 8 bits
     * of 16-bit samples (v1 truncation, see design §6.2). */
    png_set_expand(sess->png);
    png_set_palette_to_rgb(sess->png);
    png_set_gray_to_rgb(sess->png);
    png_set_tRNS_to_alpha(sess->png);
    png_set_strip_16(sess->png);

    png_read_info(sess->png, sess->info);

    /* The eXIf chunk carries a raw TIFF blob; read the Orientation tag like
     * the JPEG APP1 path, then apply the transform after the rows are decoded. */
    orientation = 1;
    png_uint_32 exifNum = 0;
    png_bytep exifData = nullptr;
    if ((png_get_eXIf_1(sess->png, sess->info, &exifNum, &exifData) &
         PNG_INFO_eXIf) &&
        exifData != nullptr) {
        const int parsed = parseTiffOrientation(exifData, exifNum);
        if (parsed != 0) {
            orientation = parsed;
        }
    }

    const int32_t width = static_cast<int32_t>(
        png_get_image_width(sess->png, sess->info));
    const int32_t height = static_cast<int32_t>(
        png_get_image_height(sess->png, sess->info));

    /* Adam7 interlace needs a per-pass row read; the single-pass loop below
     * cannot reconstruct it, so reject it explicitly instead of producing
     * wrong pixels. */
    if (png_get_interlace_type(sess->png, sess->info) != PNG_INTERLACE_NONE) {
        throw DecodeError("interlaced PNG is not supported by v1");
    }

    /* Recompute the post-transform layout and validate it against what the
     * row reader assumes: 8-bit, RGB or RGBA, one row per width*channels. */
    png_read_update_info(sess->png, sess->info);
    const int bitDepth = png_get_bit_depth(sess->png, sess->info);
    const int channels = png_get_channels(sess->png, sess->info);
    const png_size_t rowbytes = png_get_rowbytes(sess->png, sess->info);

    if (bitDepth != 8) {
        throw DecodeError("PNG bit depth must expand to 8-bit; got " +
                          std::to_string(bitDepth));
    }
    if (channels != 3 && channels != 4) {
        throw DecodeError("PNG channel layout must be RGB or RGBA; got " +
                          std::to_string(channels));
    }
    const png_size_t expectedRow =
        static_cast<png_size_t>(width) * static_cast<png_size_t>(channels);
    if (rowbytes != expectedRow) {
        throw DecodeError("PNG row size does not match width and channels");
    }

    out.allocate(width, height, limits, "PNG");

    sess->row = static_cast<png_bytep>(
        std::malloc(expectedRow * sizeof(png_byte)));
    if (sess->row == nullptr) {
        throw DecodeError("out of memory allocating PNG scanline");
    }
    png_bytep rowPointer = sess->row;

    for (int32_t y = 0; y < height; ++y) {
        png_read_rows(sess->png, &rowPointer, nullptr, 1);
        uint8_t *dst = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            const uint8_t *src = sess->row + static_cast<size_t>(x) * channels;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            if (channels == 4) {
                compositeBlack(dst[0], dst[1], dst[2], src[3]);
            }
            dst += 3;
        }
    }

    std::free(sess->row);
    sess->row = nullptr;
    png_read_end(sess->png, sess->info);
    return 0;
}

/* Releases the read/info structs on a normal C++ unwind; a longjmp path already
 * destroyed them and cleared `created`, so there is no double release. */
struct PngSessionGuard {
    PngSession *sess;

    ~PngSessionGuard() {
        if (sess != nullptr) {
            if (sess->created) {
                png_destroy_read_struct(&sess->png, &sess->info, nullptr);
            }
            delete sess;
        }
    }

    PngSessionGuard(const PngSessionGuard &) = delete;
    PngSessionGuard &operator=(const PngSessionGuard &) = delete;
};

}  // namespace

void decodePng(const uint8_t *bytes, size_t length,
               const DecodeLimits &limits, ImageBuffer &out) {
    auto *sess = new PngSession();
    sess->png = nullptr;
    sess->info = nullptr;
    sess->row = nullptr;
    sess->created = false;
    sess->data = bytes;
    sess->remaining = length;
    PngSessionGuard guard{sess};

    int orientation = 1;
    const int rc = pngSessionRun(sess, limits, out, orientation);
    if (rc != 0) {
        throw DecodeError("PNG decode failed: " + std::string(sess->message));
    }

    png_destroy_read_struct(&sess->png, &sess->info, nullptr);
    sess->created = false;
    applyOrientation(out, orientation);
}

}  // namespace ortv
