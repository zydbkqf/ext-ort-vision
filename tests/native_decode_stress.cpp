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

void corruptRound(int i) {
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
    decodeFixture(dir, "cmyk.jpg", false);
    decodeFixture(dir, "unsupported.bin", false);

    // Repeated corrupt rounds to stress session alloc/free and longjmp unwind.
    for (int i = 0; i < 200; ++i) {
        corruptRound(i);
    }

#ifdef ORTV_TEST_JPEG_FAULT
    jpegFaultCheck();
#endif

    warpCheck();
    embeddingCheck();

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
