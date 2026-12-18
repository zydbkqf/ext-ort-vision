#include "exif_orientation.h"

#include <cstring>

namespace ortv {

namespace {

uint16_t readU16(const uint8_t *p, bool littleEndian) {
    return littleEndian ? static_cast<uint16_t>(p[0] | (p[1] << 8))
                        : static_cast<uint16_t>((p[0] << 8) | p[1]);
}

uint32_t readU32(const uint8_t *p, bool littleEndian) {
    return littleEndian
               ? static_cast<uint32_t>(p[0] | (p[1] << 8) | (p[2] << 16) |
                                       (p[3] << 24))
               : static_cast<uint32_t>((p[0] << 24) | (p[1] << 16) |
                                       (p[2] << 8) | p[3]);
}

}  // namespace

int parseTiffOrientation(const uint8_t *tiff, size_t length) {
    if (length < 8) {
        return 0;
    }
    bool littleEndian;
    if (tiff[0] == 'I' && tiff[1] == 'I') {
        littleEndian = true;
    } else if (tiff[0] == 'M' && tiff[1] == 'M') {
        littleEndian = false;
    } else {
        return 0;
    }

    const uint32_t ifd0 = readU32(tiff + 4, littleEndian);
    if (ifd0 == 0 || static_cast<size_t>(ifd0) > length ||
        length - static_cast<size_t>(ifd0) < 2) {
        return 0;
    }
    const uint16_t entries = readU16(tiff + ifd0, littleEndian);
    size_t offset = ifd0 + 2;
    for (uint16_t i = 0; i < entries; ++i) {
        if (offset + 12 > length) {
            break;
        }
        const uint16_t tag = readU16(tiff + offset, littleEndian);
        if (tag == 0x0112) {
            /* Orientation is SHORT (type 3), count 1, stored inline in the
             * first two bytes of the 4-byte value field.  Reject mismatched
             * type/count rather than interpreting an arbitrary entry. */
            const uint16_t type = readU16(tiff + offset + 2, littleEndian);
            const uint32_t count = readU32(tiff + offset + 4, littleEndian);
            if (type != 3 || count != 1) {
                return 0;
            }
            const uint16_t value = readU16(tiff + offset + 8, littleEndian);
            return (value >= 1 && value <= 8) ? value : 0;
        }
        offset += 12;
    }
    return 0;
}

int parseExifOrientation(const uint8_t *data, size_t length) {
    if (length < 6 || std::memcmp(data, "Exif\0\0", 6) != 0) {
        return 0;
    }
    return parseTiffOrientation(data + 6, length - 6);
}

}  // namespace ortv
