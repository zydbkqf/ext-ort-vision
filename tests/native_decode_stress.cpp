/*
 * Native decode/resize ownership stress.  Run under ASan/UBSan:
 *
 *   tests/run-sanitizers.sh
 *
 * This never touches Zend: it exercises the libjpeg/libpng longjmp error
 * path, the heap POD session lifetime, and the resize row cache directly.
 * PHP extension ownership/lifetime is covered by the PHPT suite.
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "decoder.h"
#include "image_buffer.h"
#include "jpeg_decoder.h"
#include "preprocess.h"
#include "warp.h"
#include "embedding.h"
#include "face_align.h"

namespace {

std::vector<uint8_t> readFile(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

void decodeFixture(const std::string &dir, const std::string &name,
                   bool expectOk) {
    auto bytes = readFile(dir + "/" + name);
    if (bytes.empty()) {
        std::printf("SKIP %s (missing)\n", name.c_str());
        return;
    }
    ortv::DecodeLimits limits;
    ortv::ImageBuffer out;
    std::string error;
    bool ok = ortv::decodeImage(bytes.data(), bytes.size(), limits, out, error);
    if (ok != expectOk) {
        std::printf("FAIL %s: expected %s, got %s (%s)\n", name.c_str(),
                    expectOk ? "ok" : "reject", ok ? "ok" : "reject",
                    error.c_str());
        std::abort();
    }
    std::printf("%s %s\n", ok ? "decoded" : "rejected", name.c_str());
    if (ok) {
        ortv::ImageBuffer r = ortv::resizeRgb(out, 16, 16);
        if (r.width != 16 || r.height != 16) std::abort();
    }
}

ortv::ImageBuffer makeSolid(int w, int h, uint8_t v) {
    ortv::ImageBuffer b;
    b.width = w;
    b.height = h;
    b.channels = 3;
    b.rowStride = static_cast<size_t>(w) * 3;
    b.data.reset(new uint8_t[b.rowStride * static_cast<size_t>(h)]);
    for (size_t i = 0; i < b.rowStride * static_cast<size_t>(h); ++i) {
        b.data[i] = static_cast<uint8_t>(v + (i % 32));
    }
    return b;
}

// Truncate, flip header bytes and append garbage to a valid fixture so the
// codec parser is exercised on malformed input.  Returns an empty vector when
// the base fixture is missing (the caller skips it).
std::vector<uint8_t> mutate(const std::vector<uint8_t> &base, int i,
                            int variant) {
    std::vector<uint8_t> out = base;
    if (out.empty()) return out;
    const size_t cut =
        (static_cast<size_t>(i * 7 + variant * 13) % out.size()) + 1;
    out.resize(cut);
    if (!out.empty()) out[0] ^= static_cast<uint8_t>(i + variant);
    if (out.size() > 1) out.back() ^= static_cast<uint8_t>(i);
    for (int k = 0; k < 16; ++k) {
        out.push_back(static_cast<uint8_t>(k ^ i ^ variant));
    }
    return out;
}

void corruptCodec(const std::string &name, const std::vector<uint8_t> &bytes,
                  int i) {
    if (bytes.empty()) {
        std::printf("SKIP %s fixture (missing)\n", name.c_str());
        return;
    }
    ortv::DecodeLimits limits;
    ortv::ImageBuffer out;
    std::string error;
    // A truncated/garbled fixture must either reject cleanly or decode a
    // usable image; it must not crash, leak or touch OOB (ASan/UBSan gate).
    (void)ortv::decodeImage(bytes.data(), bytes.size(), limits, out, error);
}

void corruptRound(int i, const std::vector<uint8_t> &gif,
                  const std::vector<uint8_t> &webp,
                  const std::vector<uint8_t> &avif) {
    ortv::DecodeLimits limits;
    ortv::ImageBuffer out;
    std::string error;

    // Corrupt JPEG: SOI marker then garbage; forces the libjpeg longjmp.
    std::vector<uint8_t> jpeg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10};
    for (int k = 0; k < 64; ++k) {
        jpeg.push_back(static_cast<uint8_t>(k + i));
    }
    if (ortv::decodeImage(jpeg.data(), jpeg.size(), limits, out, error)) {
        std::fprintf(stderr, "corrupt JPEG unexpectedly decoded (round %d)\n", i);
        std::abort();
    }

    // Corrupt PNG: signature + IHDR 4x4 but garbage IDAT; forces libpng longjmp.
    std::vector<uint8_t> png = {
        0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
        0x00, 0x00, 0x00, 0x0d, 'I', 'H', 'D', 'R',
        0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04,
        0x08, 0x02, 0x00, 0x00, 0x00, 0x27, 0x91, 0x33, 0xde,
        0x00, 0x00, 0x00, 0x08, 'I', 'D', 'A', 'T'};
    for (int k = 0; k < 32; ++k) {
        png.push_back(static_cast<uint8_t>(k ^ i));
    }
    if (ortv::decodeImage(png.data(), png.size(), limits, out, error)) {
        std::fprintf(stderr, "corrupt PNG unexpectedly decoded (round %d)\n", i);
        std::abort();
    }

    // Hand-written GIF parser plus the WebP/AVIF backends on mutated fixtures.
    corruptCodec("gif", mutate(gif, i, 0), i);
    corruptCodec("webp", mutate(webp, i, 1), i);
    corruptCodec("avif", mutate(avif, i, 2), i);
}

void warpCheck() {
    const int W = 8;
    const int H = 8;
    ortv::ImageBuffer src;
    src.width = W;
    src.height = H;
    src.channels = 3;
    src.rowStride = static_cast<size_t>(W) * 3;
    src.data.reset(new uint8_t[src.rowStride * static_cast<size_t>(H)]);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            uint8_t *p = src.pixelAt(x, y);
            p[0] = static_cast<uint8_t>(x * 32);
            p[1] = static_cast<uint8_t>(y * 32);
            p[2] = 128;
        }
    }

    std::array<ortv::QuadPoint, 4> quad = {
        ortv::QuadPoint{0.0f, 0.0f}, ortv::QuadPoint{8.0f, 0.0f},
        ortv::QuadPoint{8.0f, 8.0f}, ortv::QuadPoint{0.0f, 8.0f}};
    ortv::WarpOptions opts;
    opts.width = W;
    opts.height = H;
    opts.normalize.scale = 1.0f;

    ortv::WarpTensor t = ortv::warpQuadToTensor(src, quad, opts);
    if (t.width != W || t.height != H || t.data.size() != 8 * 8 * 3) {
        std::abort();
    }
    const size_t center = static_cast<size_t>(4) * W + 4;
    if (std::abs(t.data[center] - 128.0f) > 0.5f) std::abort();
    if (std::abs(t.data[2 * 64 + center] - 128.0f) > 0.5f) std::abort();

    // A degenerate quad must be rejected rather than produce a blank strip.
    std::array<ortv::QuadPoint, 4> flat = {
        ortv::QuadPoint{1.0f, 1.0f}, ortv::QuadPoint{1.0f, 1.0f},
        ortv::QuadPoint{1.0f, 1.0f}, ortv::QuadPoint{1.0f, 1.0f}};
    bool rejected = false;
    try {
        ortv::warpQuadToTensor(src, flat, opts);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) std::abort();
    std::printf("warp identity + degenerate ok\n");
}

void embeddingCheck() {
    const std::vector<float> head = {3.0f, 4.0f};
    ortv::EmbeddingOptions opts;
    opts.pooling = ortv::EmbeddingPooling::None;
    opts.normalize = true;
    std::vector<float> v = ortv::reduceEmbedding(head.data(), {2}, opts);
    if (v.size() != 2 || std::abs(v[0] - 0.6f) > 1e-6f ||
        std::abs(v[1] - 0.8f) > 1e-6f) {
        std::abort();
    }

    // Mean over two tokens; channels average to [2, 3].
    const std::vector<float> meanHead = {1.0f, 2.0f, 3.0f, 4.0f};
    opts.pooling = ortv::EmbeddingPooling::Mean;
    opts.normalize = false;
    std::vector<float> m = ortv::reduceEmbedding(meanHead.data(), {1, 2, 2}, opts);
    if (m.size() != 2 || std::abs(m[0] - 2.0f) > 1e-6f ||
        std::abs(m[1] - 3.0f) > 1e-6f) {
        std::abort();
    }

    // Zero norm, NaN and dimension mismatch must all be rejected.
    const std::vector<float> zeros = {0.0f, 0.0f};
    ortv::EmbeddingOptions normOpts;
    normOpts.normalize = true;
    bool rejected = false;
    try {
        ortv::reduceEmbedding(zeros.data(), {2}, normOpts);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) std::abort();

    const std::vector<float> nanHead = {std::nanf(""), 2.0f};
    rejected = false;
    try {
        ortv::reduceEmbedding(nanHead.data(), {2}, opts);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) std::abort();

    ortv::EmbeddingOptions dimOpts;
    dimOpts.dimensions = 3;
    rejected = false;
    try {
        ortv::reduceEmbedding(head.data(), {2}, dimOpts);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) std::abort();
    std::printf("embedding reduce + reject ok\n");
}

void faceAlignCheck() {
    ortv::ImageBuffer src;
    src.width = 112;
    src.height = 112;
    src.channels = 3;
    src.rowStride = static_cast<size_t>(112) * 3;
    src.data.reset(new uint8_t[src.rowStride * 112]);
    for (int32_t y = 0; y < 112; ++y) {
        for (int32_t x = 0; x < 112; ++x) {
            uint8_t *p = src.pixelAt(x, y);
            p[0] = static_cast<uint8_t>(x);
            p[1] = static_cast<uint8_t>(y);
            p[2] = 128;
        }
    }

    // ArcFace 112x112 template; matching landmarks make the transform identity.
    ortv::FaceLandmarks lm = {{
        {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
        {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
    }};
    ortv::ImageBuffer out = ortv::alignFace(src, lm, 112, 112);
    if (out.width != 112 || out.height != 112) std::abort();
    const uint8_t *center = out.pixelAt(56, 56);
    if (center[0] != 56 || center[1] != 56) std::abort();

    // A collapsed configuration and a non-finite landmark must be rejected.
    ortv::FaceLandmarks flat = {{
        {1.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f},
    }};
    bool rejected = false;
    try {
        ortv::alignFace(src, flat, 112, 112);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) std::abort();

    ortv::FaceLandmarks nanLm = flat;
    nanLm[0] = {std::nanf(""), 0.0f};
    rejected = false;
    try {
        ortv::alignFace(src, nanLm, 112, 112);
    } catch (...) {
        rejected = true;
    }
    if (!rejected) std::abort();

    // Box fallback yields five finite proportions inside the box.
    ortv::FaceLandmarks boxLm = ortv::faceLandmarksFromBox(10.0f, 20.0f, 110.0f, 120.0f);
    for (const ortv::QuadPoint &p : boxLm) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || p.x < 10.0f ||
            p.x > 110.0f || p.y < 20.0f || p.y > 120.0f) {
            std::abort();
        }
    }
    std::printf("face align ok\n");
}

void faceKeypointMappingCheck() {
    std::vector<ortv::FaceNamedPoint> kps = {
        {{30.0f, 50.0f}, "left_eye"},
        {{70.0f, 50.0f}, "right_eye"},
        {{50.0f, 70.0f}, "nose"},
        {{50.0f, 85.0f}, "mouth"},
        {{10.0f, 60.0f}, "left_ear"},
        {{90.0f, 60.0f}, "right_ear"},
    };
    auto derived = ortv::faceLandmarksFromKeypoints(kps);
    if (!derived) std::abort();
    const ortv::FaceLandmarks &lm = *derived;
    if (lm[0].x != 30.0f || lm[1].x != 70.0f || lm[2].x != 50.0f) std::abort();
    // Eye distance 40, half mouth 16.4 along the horizontal eye axis.
    if (std::abs(lm[3].x - 33.6f) > 1e-3f || std::abs(lm[3].y - 85.0f) > 1e-3f) {
        std::abort();
    }
    if (std::abs(lm[4].x - 66.4f) > 1e-3f || std::abs(lm[4].y - 85.0f) > 1e-3f) {
        std::abort();
    }

    // Mirrored eye order (left/right swapped) is corrected by handedness, so the
    // derived eye axis stays left-to-right.
    std::vector<ortv::FaceNamedPoint> swapped = {
        {{70.0f, 50.0f}, "left_eye"}, {{30.0f, 50.0f}, "right_eye"},
        {{50.0f, 70.0f}, "nose"}, {{50.0f, 85.0f}, "mouth"},
    };
    auto swappedLm = ortv::faceLandmarksFromKeypoints(swapped);
    if (!swappedLm || swappedLm->at(0).x != 30.0f || swappedLm->at(1).x != 70.0f) {
        std::abort();
    }

    // A missing mouth centre cannot form the two corners.
    std::vector<ortv::FaceNamedPoint> noMouth = {
        {{30.0f, 50.0f}, "left_eye"}, {{70.0f, 50.0f}, "right_eye"},
        {{50.0f, 70.0f}, "nose"},
    };
    if (ortv::faceLandmarksFromKeypoints(noMouth)) std::abort();

    // Eyes too close to form a stable triangle.
    std::vector<ortv::FaceNamedPoint> tiny = {
        {{30.0f, 50.0f}, "left_eye"}, {{30.4f, 50.0f}, "right_eye"},
        {{30.0f, 70.0f}, "nose"}, {{30.0f, 85.0f}, "mouth"},
    };
    if (ortv::faceLandmarksFromKeypoints(tiny)) std::abort();
    std::printf("face keypoint mapping ok\n");
}

#ifdef ORTV_TEST_JPEG_FAULT
void jpegFaultCheck() {
    // Failure before create: a zeroed, not-yet-live decompressor must tear down
    // without reading a garbage memory manager.
    if (!ortv::jpegDecodeSimulateCreateFailure(false)) std::abort();
    // Failure right after create: the allocated memory manager must be released.
    if (!ortv::jpegDecodeSimulateCreateFailure(true)) std::abort();
    std::printf("jpeg create-failure teardown ok\n");
}
#endif

}  // namespace

int main(int argc, char **argv) {
    const std::string dir = argc > 1 ? argv[1] : "tests/fixtures";

    decodeFixture(dir, "rgb.jpg", true);
    decodeFixture(dir, "gray.jpg", true);
    decodeFixture(dir, "palette.png", true);
    decodeFixture(dir, "rgba.png", true);
    decodeFixture(dir, "gray.png", true);
    decodeFixture(dir, "odd-size.png", true);
    decodeFixture(dir, "exif-orientation.jpg", true);
    decodeFixture(dir, "exif-orientation.png", true);
    decodeFixture(dir, "gray16-ramp.png", true);
    decodeFixture(dir, "interlaced.png", false);
    decodeFixture(dir, "truncated.png", false);
    decodeFixture(dir, "oversized.png", false);
    decodeFixture(dir, "oversized-pixels.png", false);
    decodeFixture(dir, "oversized.jpg", false);
    decodeFixture(dir, "cmyk.jpg", false);
    decodeFixture(dir, "unsupported.bin", false);

    // GIF / WebP / AVIF parsers through the same dispatch.
    decodeFixture(dir, "palette.gif", true);
    decodeFixture(dir, "palette-offset.gif", true);
    decodeFixture(dir, "rgba.gif", true);
    decodeFixture(dir, "interlace-band.gif", true);
    decodeFixture(dir, "transparent.gif", true);
    decodeFixture(dir, "transparent-kept.gif", true);
    decodeFixture(dir, "palette.webp", true);
    decodeFixture(dir, "rgba.webp", true);
    decodeFixture(dir, "palette.avif", true);
    decodeFixture(dir, "rgba.avif", true);
    decodeFixture(dir, "oversized.gif", false);

    // Repeated corrupt rounds to stress session alloc/free and longjmp unwind.
    const std::vector<uint8_t> gif = readFile(dir + "/palette.gif");
    const std::vector<uint8_t> webp = readFile(dir + "/palette.webp");
    const std::vector<uint8_t> avif = readFile(dir + "/palette.avif");
    for (int i = 0; i < 200; ++i) {
        corruptRound(i, gif, webp, avif);
    }

#ifdef ORTV_TEST_JPEG_FAULT
    jpegFaultCheck();
#endif

    warpCheck();
    embeddingCheck();
    faceAlignCheck();
    faceKeypointMappingCheck();

    // Resize row-cache stress: solid sources across down/up/non-square targets.
    ortv::ImageBuffer src = makeSolid(37, 29, 120);
    const int targets[][2] = {{16, 16}, {5, 5}, {9, 11}, {1, 8}, {8, 1},
                              {22, 18}, {4, 3}, {40, 24}};
    for (const auto &t : targets) {
        ortv::ImageBuffer r = ortv::resizeRgb(src, t[0], t[1]);
        if (r.width != t[0] || r.height != t[1]) std::abort();
    }

    std::printf("NATIVE STRESS OK\n");
    return 0;
}
