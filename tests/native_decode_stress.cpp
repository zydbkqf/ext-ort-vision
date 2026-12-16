/*
 * Native decode/resize ownership stress.  Run under ASan/UBSan:
 *
 *   tests/run-sanitizers.sh
 *
 * This never touches Zend: it exercises the libjpeg/libpng longjmp error
 * path, the heap POD session lifetime, and the resize row cache directly.
 * PHP extension ownership/lifetime is covered by the PHPT suite.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "decoder.h"
#include "image_buffer.h"
#include "preprocess.h"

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
