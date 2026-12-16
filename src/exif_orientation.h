#ifndef PHP_ORT_VISION_EXIF_ORIENTATION_H
#define PHP_ORT_VISION_EXIF_ORIENTATION_H

#include <cstddef>
#include <cstdint>

namespace ortv {

/* Parse Orientation tag (0x0112) from a JPEG APP1 EXIF payload (starts with
 * the "Exif\0\0" signature).  Returns 0 when absent or unparseable. */
int parseExifOrientation(const uint8_t *data, size_t length);

/* Parse Orientation tag from a raw TIFF blob (the PNG eXIf chunk payload starts
 * directly with the TIFF header, no Exif signature).  Returns 0 on failure. */
int parseTiffOrientation(const uint8_t *tiff, size_t length);

}  // namespace ortv

#endif  // PHP_ORT_VISION_EXIF_ORIENTATION_H
