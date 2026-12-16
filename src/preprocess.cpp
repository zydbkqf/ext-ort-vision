#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "vision_error.h"

namespace ortv {

namespace {

constexpr int32_t kMaxModelDimension = 4096;
constexpr size_t kMaxModelPixels = 4096u * 4096u;

/* INTER_RESIZE_COEF_SCALE: 1 << 11, matching the OpenCV 8U linear resampler. */
constexpr int kCoefScale = 1 << 11;

struct ResizeTab {
    int32_t ofs;
    int16_t w0;
    int16_t w1;
};

inline int32_t floorToInt(float v) {
    return static_cast<int32_t>(std::floor(v));
}

/*
 * Build the per-axis bilinear lookup.  `edgeReset` mirrors the OpenCV generic
 * horizontal path: an out-of-range edge sample collapses onto the boundary
 * pixel and its weight is cleared.  The vertical path keeps the raw edge
 * weight and clips the row pointers at combine time, so the tab is left
 * unclamped there.
 */
void buildAxisTab(int32_t srcLen, int32_t dstLen, bool edgeReset,
                  std::vector<ResizeTab> &tab) {
    tab.resize(dstLen);
    for (int32_t d = 0; d < dstLen; ++d) {
        float f = (static_cast<float>(d) + 0.5f) *
                      static_cast<float>(srcLen) / static_cast<float>(dstLen) -
                  0.5f;
        int32_t s = floorToInt(f);
        f -= static_cast<float>(s);

        if (edgeReset) {
            if (s < 0) {
                f = 0.0f;
                s = 0;
            }
            if (s >= srcLen - 1) {
                f = 0.0f;
                s = srcLen - 1;
            }
        }

        tab[d].ofs = s;
        tab[d].w0 = static_cast<int16_t>(
            std::lround((1.0f - f) * kCoefScale));
        tab[d].w1 = static_cast<int16_t>(std::lround(f * kCoefScale));
    }
}

void resizeRgbBuffer(const ImageBuffer &img, int32_t dstW, int32_t dstH,
                     ImageBuffer &out) {
    const int32_t sw = img.width;
    const int32_t sh = img.height;
    const int32_t cn = img.channels;

    std::vector<ResizeTab> xtab;
    std::vector<ResizeTab> ytab;
    buildAxisTab(sw, dstW, true, xtab);
    buildAxisTab(sh, dstH, false, ytab);

    /* Horizontal pass: uchar -> int intermediate, source height kept. */
    std::vector<int32_t> hbuf(static_cast<size_t>(sh) * dstW * cn);
    for (int32_t y = 0; y < sh; ++y) {
        const uint8_t *S = img.pixelAt(0, y);
        int32_t *D = hbuf.data() + static_cast<size_t>(y) * dstW * cn;
        for (int32_t dx = 0; dx < dstW; ++dx) {
            const ResizeTab &t = xtab[dx];
            const int32_t s0 = t.ofs;
            const int32_t s1 = std::min(s0 + 1, sw - 1);
            for (int c = 0; c < cn; ++c) {
                D[dx * cn + c] =
                    static_cast<int32_t>(S[s0 * cn + c]) * t.w0 +
                    static_cast<int32_t>(S[s1 * cn + c]) * t.w1;
            }
        }
    }

    out.channels = cn;
    out.rowStride = static_cast<size_t>(dstW) * cn;
    out.data.reset(new uint8_t[out.rowStride * static_cast<size_t>(dstH)]);
    out.width = dstW;
    out.height = dstH;

    /* Vertical pass: int intermediate -> uchar, the OpenCV 8U fixed-point cast. */
    for (int32_t dy = 0; dy < dstH; ++dy) {
        const ResizeTab &t = ytab[dy];
        const int32_t r0 = std::clamp(t.ofs, 0, sh - 1);
        const int32_t r1 = std::clamp(t.ofs + 1, 0, sh - 1);
        const int32_t *S0 = hbuf.data() + static_cast<size_t>(r0) * dstW * cn;
        const int32_t *S1 = hbuf.data() + static_cast<size_t>(r1) * dstW * cn;
        uint8_t *D = out.pixelAt(0, dy);
        for (int x = 0; x < dstW * cn; ++x) {
            int32_t v =
                ((static_cast<int32_t>(t.w0) * (S0[x] >> 4)) >> 16) +
                ((static_cast<int32_t>(t.w1) * (S1[x] >> 4)) >> 16) + 2;
            v >>= 2;
            D[x] = static_cast<uint8_t>(std::clamp(v, 0, 255));
        }
    }
}

void validateTarget(int32_t dstW, int32_t dstH) {
    if (dstW <= 0 || dstH <= 0) {
        throw DecodeError("resize: target size must be positive");
    }
    if (dstW > kMaxModelDimension || dstH > kMaxModelDimension) {
        throw DecodeError("resize: dimension exceeds " +
                          std::to_string(kMaxModelDimension) + " pixels");
    }
    if (static_cast<size_t>(dstW) > std::numeric_limits<size_t>::max() / dstH) {
        throw DecodeError("resize: target size overflows");
    }
    const size_t canvasPixels = static_cast<size_t>(dstW) * dstH;
    if (canvasPixels > kMaxModelPixels) {
        throw DecodeError("resize: pixel count exceeds the configured limit");
    }
}

}  // namespace

ImageBuffer resizeRgb(const ImageBuffer &img, int32_t dstW, int32_t dstH) {
    if (img.empty()) {
        throw DecodeError("resize: source image is empty");
    }
    validateTarget(dstW, dstH);

    ImageBuffer out;
    resizeRgbBuffer(img, dstW, dstH, out);
    return out;
}

ModelInput letterboxRgb(const ImageBuffer &img, int32_t dstW, int32_t dstH,
                        int32_t pad) {
    if (img.empty() || img.width <= 0 || img.height <= 0) {
        throw DecodeError("letterbox: source image is empty");
    }
    validateTarget(dstW, dstH);
    if (pad < 0 || pad > 255) {
        throw DecodeError("letterbox: pad must be in 0..255");
    }
    if (static_cast<size_t>(dstW) > std::numeric_limits<size_t>::max() / dstH) {
        throw DecodeError("letterbox: target size overflows");
    }
    const size_t canvasPixels = static_cast<size_t>(dstW) * dstH;
    if (canvasPixels > kMaxModelPixels) {
        throw DecodeError("letterbox: model pixels exceed the configured limit");
    }
    if (canvasPixels > std::numeric_limits<size_t>::max() / 3) {
        throw DecodeError("letterbox: canvas buffer overflows size_t");
    }

    ModelInput out;
    LetterboxGeo &geo = out.geo;
    geo.srcW = img.width;
    geo.srcH = img.height;
    geo.dstW = dstW;
    geo.dstH = dstH;

    geo.scale = std::min(static_cast<float>(dstW) / static_cast<float>(img.width),
                         static_cast<float>(dstH) / static_cast<float>(img.height));

    int32_t rw = std::lround(static_cast<float>(img.width) * geo.scale);
    int32_t rh = std::lround(static_cast<float>(img.height) * geo.scale);
    rw = std::clamp(rw, 1, dstW);
    rh = std::clamp(rh, 1, dstH);
    geo.resizedW = rw;
    geo.resizedH = rh;
    geo.scaleX = static_cast<float>(rw) / static_cast<float>(img.width);
    geo.scaleY = static_cast<float>(rh) / static_cast<float>(img.height);
    geo.padX = (dstW - rw) / 2;
    geo.padY = (dstH - rh) / 2;

    ImageBuffer resized;
    resizeRgbBuffer(img, rw, rh, resized);

    std::vector<uint8_t> canvas(canvasPixels * 3,
                                static_cast<uint8_t>(pad));
    for (int32_t ry = 0; ry < rh; ++ry) {
        const uint8_t *srcRow = resized.pixelAt(0, ry);
        uint8_t *dstRow = canvas.data() +
            (static_cast<size_t>(geo.padY + ry) * dstW + geo.padX) * 3;
        std::memcpy(dstRow, srcRow, static_cast<size_t>(rw) * 3);
    }

    out.data.resize(canvasPixels * 3);
    out.width = dstW;
    out.height = dstH;

    /* NCHW: channel-major over rows and columns, normalized to 0..1. */
    for (int32_t c = 0; c < 3; ++c) {
        const size_t channelBase = static_cast<size_t>(c) * canvasPixels;
        for (size_t i = 0; i < canvasPixels; ++i) {
            out.data[channelBase + i] =
                static_cast<float>(canvas[i * 3 + c]) / 255.0f;
        }
    }
    return out;
}

}  // namespace ortv
