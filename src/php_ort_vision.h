#ifndef PHP_ORT_VISION_H
#define PHP_ORT_VISION_H

#include <memory>

#include "php.h"
#include "image_buffer.h"
#include "detection.h"

#define PHP_ORTVISION_EXTNAME "ortvision"
#define PHP_ORTVISION_VERSION "0.1.0"

extern zend_module_entry ortvision_module_entry;
#define phpext_ortvision_ptr &ortvision_module_entry

namespace ortv {
namespace zend {

struct ImageObject {
    ImageBuffer *buffer;
    zend_object std;
};

struct DetectionObject {
    ortv::Detection *det;
    zend_object std;
};

struct DetectionResultObject {
    ortv::DetectionResult *result;
    zend_object std;
};

}  // namespace zend
}  // namespace ortv

#endif  // PHP_ORT_VISION_H
