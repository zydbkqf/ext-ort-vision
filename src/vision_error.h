/*
 * Shared decode exception.  It is translated into a PHP DecodeException at the
 * Zend boundary; the decoder adapters never throw PHP exceptions themselves.
 */

#ifndef PHP_ORT_VISION_ERROR_H
#define PHP_ORT_VISION_ERROR_H

#include <stdexcept>
#include <string>

namespace ortv {

class DecodeError : public std::runtime_error {
public:
    explicit DecodeError(const std::string &message)
        : std::runtime_error(message) {}
};

}  // namespace ortv

#endif  // PHP_ORT_VISION_ERROR_H
