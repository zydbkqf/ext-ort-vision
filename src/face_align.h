/*
 * ArcFace face alignment: five source landmarks (left eye, right eye, nose,
 * left mouth corner, right mouth corner) are mapped onto the canonical 112x112
 * template by a least-squares similarity transform, then inverse-warped into an
 * owned RGB crop.  Pure C++ over the owned ImageBuffer; no Zend or ORT types.
 */

#ifndef PHP_ORT_VISION_FACE_ALIGN_H
#define PHP_ORT_VISION_FACE_ALIGN_H

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "db_detection.h"
#include "image_buffer.h"

namespace ortv {

/* Ordered left eye, right eye, nose, left mouth, right mouth, in source pixels. */
using FaceLandmarks = std::array<QuadPoint, 5>;

/* A named detector keypoint, e.g. the BlazeFace six-point set. */
struct FaceNamedPoint {
    QuadPoint point;
    std::string name;
};

/*
 * Canonical proportions inside an axis-aligned box, used only when the caller
 * has no five landmarks.  Removes the aspect mismatch but cannot undo in-plane
 * rotation the way real landmarks do.  Throws DecodeError on a non-finite box
 * or non-positive extent.
 */
FaceLandmarks faceLandmarksFromBox(float x0, float y0, float x1, float y1);

/*
 * Align `src` to a `width` x `height` RGB crop by the similarity that maps
 * `landmarks` onto the scaled ArcFace template.  Throws DecodeError on an empty
 * source, non-positive extents, non-finite landmarks, or a degenerate landmark
 * configuration that collapses to one point.
 */
ImageBuffer alignFace(const ImageBuffer &src, const FaceLandmarks &landmarks,
                      int32_t width, int32_t height);

/*
 * Derive the five ArcFace landmarks from a detector's named keypoints.  Uses
 * the two eyes, nose and mouth centre: the eye order is corrected by handedness
 * so the source triangle matches the template, and the mouth centre is split
 * into two corners along the eye axis (half mouth width 0.41 of the eye
 * distance).  Ear points are dropped.  Returns nullopt when an expected point
 * is missing or the eyes are too close to form a stable triangle.
 */
std::optional<FaceLandmarks> faceLandmarksFromKeypoints(
    const std::vector<FaceNamedPoint> &points);

}  // namespace ortv

#endif  // PHP_ORT_VISION_FACE_ALIGN_H
