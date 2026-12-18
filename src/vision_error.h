/*
 * Shared decode exception.  It is translated into a PHP DecodeException at the
 * Zend boundary; the decoder adapters never throw PHP exceptions themselves.
 */

#ifndef PHP_ORT_VISION_ERROR_H
#define PHP_ORT_VISION_ERROR_H

#include <limits>
#include <stdexcept>
#include <string>

namespace ortv {

class DecodeError : public std::runtime_error {
public:
    explicit DecodeError(const std::string &message)
        : std::runtime_error(message) {}
};

/*
 * Thrown only when the invoked adapter method (e.g. Imagick::getImageBlob)
 * raised a pending PHP exception.  Unlike DecodeError it carries no message:
 * the caller must leave EG(exception) untouched and let that original PHP
 * exception propagate, instead of converting it into a decode failure.
 */
class PendingPhpException : public std::exception {
public:
    const char *what() const noexcept override { return "pending php exception"; }
};

/* Overflow-checked product of non-negative sizing factors.  Prevents a size_t
 * wrap (notably on 32-bit builds) from allocating a tiny buffer that is then
 * filled out of bounds. */
inline size_t sizeProduct(size_t a, size_t b, const char *what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw DecodeError(std::string(what) + ": allocation size overflows");
    }
    return a * b;
}

}  // namespace ortv

#endif  // PHP_ORT_VISION_ERROR_H
