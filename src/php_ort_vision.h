#ifndef PHP_ORT_VISION_H
#define PHP_ORT_VISION_H

#include <memory>

#include "php.h"
#include "image_buffer.h"
#include "detection.h"
#include "db_detection.h"
#include "tracker.h"

#define PHP_ORT_VISION_EXTNAME "ort_vision"
#define PHP_ORT_VISION_VERSION "0.1.1"

extern zend_module_entry ort_vision_module_entry;
#define phpext_ort_vision_ptr &ort_vision_module_entry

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

struct TextRegionObject {
    ortv::TextRegion *region;
    zend_object std;
};

struct TextLineObject {
    ortv::OcrLine *line;
    zend_object std;
};

struct TrackerObject {
    ortv::Tracker *tracker;
    zend_object std;
};

}  // namespace zend
}  // namespace ortv

#endif  // PHP_ORT_VISION_H
