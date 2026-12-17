#include "face_align.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

#include "vision_error.h"

namespace ortv {

namespace {

constexpr std::array<QuadPoint, 5> kArcFaceTemplate = {{
    {38.2946f, 51.6963f},
    {73.5318f, 51.5014f},
    {56.0252f, 71.7366f},
    {41.5493f, 92.3655f},
    {70.7299f, 92.2041f},
}};

struct Similarity {
    double a = 0.0;
    double b = 0.0;
    double tx = 0.0;
    double ty = 0.0;
};

Similarity solveSimilarity(const FaceLandmarks &source,
                          const FaceLandmarks &target) {
    double ata[4][4] = {};
    double atb[4] = {};
    for (std::size_t i = 0; i < 5; ++i) {
        const double x = source[i].x;
        const double y = source[i].y;
        const double rows[2][4] = {{x, -y, 1.0, 0.0}, {y, x, 0.0, 1.0}};
        const double rhs[2] = {target[i].x, target[i].y};
        for (int r = 0; r < 2; ++r) {
            for (int c = 0; c < 4; ++c) {
                for (int k = 0; k < 4; ++k) {
                    ata[c][k] += rows[r][c] * rows[r][k];
                }
                atb[c] += rows[r][c] * rhs[r];
            }
        }
    }

    double augmented[4][5] = {};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) augmented[r][c] = ata[r][c];
        augmented[r][4] = atb[r];
    }
    for (int column = 0; column < 4; ++column) {
        int pivot = column;
        for (int row = column + 1; row < 4; ++row) {
            if (std::abs(augmented[row][column]) > std::abs(augmented[pivot][column])) {
                pivot = row;
            }
        }
        if (!(std::abs(augmented[pivot][column]) > 1e-12)) {
            throw DecodeError("alignFace: landmarks are degenerate");
        }
        if (pivot != column) {
            for (int c = 0; c < 5; ++c) {
                std::swap(augmented[pivot][c], augmented[column][c]);
            }
        }
        const double divisor = augmented[column][column];
        for (int c = column; c < 5; ++c) augmented[column][c] /= divisor;
        for (int row = 0; row < 4; ++row) {
            if (row == column) continue;
            const double factor = augmented[row][column];
            for (int c = column; c < 5; ++c) {
                augmented[row][c] -= factor * augmented[column][c];
            }
        }
    }

    Similarity result{augmented[0][4], augmented[1][4], augmented[2][4],
                      augmented[3][4]};
    const double scale = std::hypot(result.a, result.b);
    if (!std::isfinite(scale) || !(scale > 1e-9)) {
        throw DecodeError("alignFace: landmarks collapse to one point");
    }
    return result;
}

struct Rgb {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

Rgb readPixel(const ImageBuffer &img, int32_t x, int32_t y) {
    const uint8_t *p = img.pixelAt(x, y);
    return {static_cast<float>(p[0]), static_cast<float>(p[1]),
            static_cast<float>(p[2])};
}

Rgb sampleBilinear(const ImageBuffer &img, double x, double y) {
    const double clampedX = std::clamp(x, 0.0, static_cast<double>(img.width - 1));
    const double clampedY = std::clamp(y, 0.0, static_cast<double>(img.height - 1));
    const int32_t x0 = static_cast<int32_t>(std::floor(clampedX));
    const int32_t y0 = static_cast<int32_t>(std::floor(clampedY));
    const int32_t x1 = std::min(x0 + 1, img.width - 1);
    const int32_t y1 = std::min(y0 + 1, img.height - 1);
    const float fx = static_cast<float>(clampedX - x0);
    const float fy = static_cast<float>(clampedY - y0);

    const Rgb p00 = readPixel(img, x0, y0);
    const Rgb p10 = readPixel(img, x1, y0);
    const Rgb p01 = readPixel(img, x0, y1);
    const Rgb p11 = readPixel(img, x1, y1);
    const auto lerp = [fx, fy](float a, float b, float c, float d) {
        const float top = a + (b - a) * fx;
        const float bottom = c + (d - c) * fx;
        return top + (bottom - top) * fy;
    };
    return {lerp(p00.r, p10.r, p01.r, p11.r),
            lerp(p00.g, p10.g, p01.g, p11.g),
            lerp(p00.b, p10.b, p01.b, p11.b)};
}

}  // namespace

FaceLandmarks faceLandmarksFromBox(float x0, float y0, float x1, float y1) {
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) ||
        !std::isfinite(y1) || x1 <= x0 || y1 <= y0) {
        throw DecodeError("face box must have finite coordinates and positive extents");
    }
    const float w = x1 - x0;
    const float h = y1 - y0;
    return {{
        {x0 + w * 0.35f, y0 + h * 0.38f},
        {x0 + w * 0.65f, y0 + h * 0.38f},
        {x0 + w * 0.50f, y0 + h * 0.55f},
        {x0 + w * 0.38f, y0 + h * 0.78f},
        {x0 + w * 0.62f, y0 + h * 0.78f},
    }};
}

std::optional<FaceLandmarks> faceLandmarksFromKeypoints(
    const std::vector<FaceNamedPoint> &points) {
    std::optional<QuadPoint> leftEye, rightEye, nose, mouth;
    for (const FaceNamedPoint &k : points) {
        if (k.name == "left_eye") leftEye = k.point;
        else if (k.name == "right_eye") rightEye = k.point;
        else if (k.name == "nose") nose = k.point;
        else if (k.name == "mouth") mouth = k.point;
    }
    if (!leftEye || !rightEye || !nose || !mouth) return std::nullopt;

    QuadPoint eyeA = *leftEye;
    QuadPoint eyeB = *rightEye;
    /* Correct the eye order by handedness: a mirrored eye/nose triangle would
     * break the similarity solve, so match the template's orientation. */
    const float cross = (eyeB.x - eyeA.x) * (nose->y - eyeA.y) -
                        (eyeB.y - eyeA.y) * (nose->x - eyeA.x);
    if (cross < 0.0f) std::swap(eyeA, eyeB);

    const float dx = eyeB.x - eyeA.x;
    const float dy = eyeB.y - eyeA.y;
    const float eyeDistance = std::hypot(dx, dy);
    if (!(eyeDistance > 1.0f)) return std::nullopt;

    const float ax = dx / eyeDistance;
    const float ay = dy / eyeDistance;
    const float halfMouth = eyeDistance * 0.41f;

    FaceLandmarks out;
    out[0] = eyeA;
    out[1] = eyeB;
    out[2] = *nose;
    out[3] = {mouth->x - ax * halfMouth, mouth->y - ay * halfMouth};
    out[4] = {mouth->x + ax * halfMouth, mouth->y + ay * halfMouth};
    return out;
}

ImageBuffer alignFace(const ImageBuffer &src, const FaceLandmarks &landmarks,
                      int32_t width, int32_t height) {
    if (src.empty()) {
        throw DecodeError("alignFace: source image is empty");
    }
    if (width <= 0 || height <= 0) {
        throw DecodeError("alignFace: output extents must be positive");
    }
    if (static_cast<size_t>(width) > std::numeric_limits<size_t>::max() / height) {
        throw DecodeError("alignFace: output size overflows");
    }
    for (const QuadPoint &p : landmarks) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
            throw DecodeError("alignFace: landmark is non-finite");
        }
    }

    FaceLandmarks target = kArcFaceTemplate;
    const float scaleX = static_cast<float>(width) / 112.0f;
    const float scaleY = static_cast<float>(height) / 112.0f;
    for (QuadPoint &p : target) {
        p.x *= scaleX;
        p.y *= scaleY;
    }
    const Similarity t = solveSimilarity(landmarks, target);
    const double denominator = t.a * t.a + t.b * t.b;

    ImageBuffer out;
    out.channels = 3;
    out.width = width;
    out.height = height;
    out.rowStride = static_cast<size_t>(width) * 3;
    out.data.reset(new uint8_t[out.rowStride * static_cast<size_t>(height)]);

    for (int32_t y = 0; y < height; ++y) {
        uint8_t *row = out.pixelAt(0, y);
        for (int32_t x = 0; x < width; ++x) {
            const double dx = x + 0.5 - t.tx;
            const double dy = y + 0.5 - t.ty;
            const double sx = (t.a * dx + t.b * dy) / denominator;
            const double sy = (-t.b * dx + t.a * dy) / denominator;
            const Rgb pixel = sampleBilinear(src, sx - 0.5, sy - 0.5);
            uint8_t *dst = row + static_cast<size_t>(x) * 3;
            dst[0] = static_cast<uint8_t>(std::clamp(std::lround(pixel.r), 0L, 255L));
            dst[1] = static_cast<uint8_t>(std::clamp(std::lround(pixel.g), 0L, 255L));
            dst[2] = static_cast<uint8_t>(std::clamp(std::lround(pixel.b), 0L, 255L));
        }
    }
    return out;
}

}  // namespace ortv
