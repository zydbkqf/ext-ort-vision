#include "php_ort_vision.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

extern "C" {
#include "php.h"
#include "php_streams.h"
#include "zend_exceptions.h"
#include "ext/spl/spl_exceptions.h"
#include "ext/standard/info.h"
}

#include "decoder.h"
#include "webp_decoder.h"
#include "gif_decoder.h"
#include "avif_decoder.h"
#include "gd_adapter.h"
#include "imagick_adapter.h"
#include "core_bridge.h"
#include "preprocess.h"
#include "detection.h"
#include "recognition.h"
#include "db_detection.h"
#include "warp.h"
#include "classify.h"
#include "document.h"
#include "blazeface.h"
#include "movenet.h"
#include "segmentation.h"
#include "embedding.h"
#include "face_align.h"
#include "tracker.h"
#include "vision_error.h"

namespace {

zend_class_entry *image_ce = nullptr;
zend_class_entry *detection_ce = nullptr;
zend_class_entry *detection_result_ce = nullptr;
zend_class_entry *text_region_ce = nullptr;
zend_class_entry *text_line_ce = nullptr;
zend_class_entry *ocr_ce = nullptr;
zend_class_entry *tracker_ce = nullptr;
zend_class_entry *decode_exception_ce = nullptr;
zend_object_handlers image_handlers;
zend_object_handlers detection_handlers;
zend_object_handlers result_handlers;
zend_object_handlers region_handlers;
zend_object_handlers line_handlers;
zend_object_handlers tracker_handlers;

/* PHP 8.4 introduced zend_register_internal_class_with_flags().  Older 8.x
 * releases expose only zend_register_internal_class_ex(); set the same class
 * flags after registration so the public class surface stays identical. */
zend_class_entry *registerClassWithFlags(
    zend_class_entry *ce, zend_class_entry *parent, uint32_t flags) {
#if PHP_VERSION_ID >= 80400
    return zend_register_internal_class_with_flags(ce, parent, flags);
#else
    zend_class_entry *registered = zend_register_internal_class_ex(ce, parent);
    if (registered != nullptr) {
        registered->ce_flags |= flags;
    }
    return registered;
#endif
}

static void throwDecodeError(const std::string &message);
static void convertCppException();

ortv::zend::ImageObject *imageObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortv::zend::ImageObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortv::zend::ImageObject, std));
}

ortv::zend::DetectionObject *detectionObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortv::zend::DetectionObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortv::zend::DetectionObject, std));
}

ortv::zend::DetectionResultObject *resultObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortv::zend::DetectionResultObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortv::zend::DetectionResultObject, std));
}

ortv::zend::TextRegionObject *regionObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortv::zend::TextRegionObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortv::zend::TextRegionObject, std));
}

ortv::zend::TextLineObject *lineObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortv::zend::TextLineObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortv::zend::TextLineObject, std));
}

ortv::zend::TrackerObject *trackerObjectFromZendObject(zend_object *object) {
    return reinterpret_cast<ortv::zend::TrackerObject *>(
        reinterpret_cast<char *>(object) -
        offsetof(ortv::zend::TrackerObject, std));
}

zend_object *imageCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortv::zend::ImageObject *>(
        zend_object_alloc(sizeof(ortv::zend::ImageObject), ce));
    object->buffer = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &image_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void imageFreeObject(zend_object *object) {
    auto *self = imageObjectFromZendObject(object);
    delete self->buffer;
    self->buffer = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *imageCloneObject(zend_object *object) {
    auto *source = imageObjectFromZendObject(object);
    zend_object *clone = imageCreateObject(object->ce);
    auto *target = imageObjectFromZendObject(clone);

    if (source->buffer != nullptr) {
        try {
            const ortv::ImageBuffer &src = *source->buffer;
            auto copy = std::make_unique<ortv::ImageBuffer>();
            copy->width = src.width;
            copy->height = src.height;
            copy->channels = src.channels;
            copy->rowStride = src.rowStride;
            copy->data.reset(new uint8_t[src.byteSize()]);
            std::memcpy(copy->data.get(), src.data.get(), src.byteSize());
            target->buffer = copy.release();
        } catch (...) {
            delete target->buffer;
            target->buffer = nullptr;
            convertCppException();
        }
    }

    if (EG(exception) == nullptr) {
        zend_objects_clone_members(clone, object);
    }
    return clone;
}

zend_object *detectionCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortv::zend::DetectionObject *>(
        zend_object_alloc(sizeof(ortv::zend::DetectionObject), ce));
    object->det = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &detection_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void detectionFreeObject(zend_object *object) {
    auto *self = detectionObjectFromZendObject(object);
    delete self->det;
    self->det = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *detectionCloneObject(zend_object *object) {
    auto *source = detectionObjectFromZendObject(object);
    zend_object *clone = detectionCreateObject(object->ce);
    auto *target = detectionObjectFromZendObject(clone);
    if (source->det != nullptr) {
        try {
            target->det = new ortv::Detection(*source->det);
        } catch (...) {
            delete target->det;
            target->det = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) {
        zend_objects_clone_members(clone, object);
    }
    return clone;
}

zend_object *resultCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortv::zend::DetectionResultObject *>(
        zend_object_alloc(sizeof(ortv::zend::DetectionResultObject), ce));
    object->result = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &result_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void resultFreeObject(zend_object *object) {
    auto *self = resultObjectFromZendObject(object);
    delete self->result;
    self->result = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *resultCloneObject(zend_object *object) {
    auto *source = resultObjectFromZendObject(object);
    zend_object *clone = resultCreateObject(object->ce);
    auto *target = resultObjectFromZendObject(clone);
    if (source->result != nullptr) {
        try {
            target->result = new ortv::DetectionResult(*source->result);
        } catch (...) {
            delete target->result;
            target->result = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) {
        zend_objects_clone_members(clone, object);
    }
    return clone;
}

static zend_object *buildDetection(const ortv::Detection &det) {
    zend_object *object = detectionCreateObject(detection_ce);
    try {
        detectionObjectFromZendObject(object)->det = new ortv::Detection(det);
    } catch (...) {
        convertCppException();
    }
    return object;
}

static zend_object *buildDetectionResult(const ortv::DetectionResult &result) {
    zend_object *object = resultCreateObject(detection_result_ce);
    try {
        resultObjectFromZendObject(object)->result =
            new ortv::DetectionResult(result);
    } catch (...) {
        convertCppException();
    }
    return object;
}

zend_object *regionCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortv::zend::TextRegionObject *>(
        zend_object_alloc(sizeof(ortv::zend::TextRegionObject), ce));
    object->region = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &region_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void regionFreeObject(zend_object *object) {
    auto *self = regionObjectFromZendObject(object);
    delete self->region;
    self->region = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *regionCloneObject(zend_object *object) {
    auto *source = regionObjectFromZendObject(object);
    zend_object *clone = regionCreateObject(object->ce);
    auto *target = regionObjectFromZendObject(clone);
    if (source->region != nullptr) {
        try {
            target->region = new ortv::TextRegion(*source->region);
        } catch (...) {
            delete target->region;
            target->region = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) {
        zend_objects_clone_members(clone, object);
    }
    return clone;
}

zend_object *lineCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortv::zend::TextLineObject *>(
        zend_object_alloc(sizeof(ortv::zend::TextLineObject), ce));
    object->line = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &line_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void lineFreeObject(zend_object *object) {
    auto *self = lineObjectFromZendObject(object);
    delete self->line;
    self->line = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *lineCloneObject(zend_object *object) {
    auto *source = lineObjectFromZendObject(object);
    zend_object *clone = lineCreateObject(object->ce);
    auto *target = lineObjectFromZendObject(clone);
    if (source->line != nullptr) {
        try {
            target->line = new ortv::OcrLine(*source->line);
        } catch (...) {
            delete target->line;
            target->line = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) {
        zend_objects_clone_members(clone, object);
    }
    return clone;
}

zend_object *trackerCreateObject(zend_class_entry *ce) {
    auto *object = reinterpret_cast<ortv::zend::TrackerObject *>(
        zend_object_alloc(sizeof(ortv::zend::TrackerObject), ce));
    object->tracker = nullptr;
    zend_object_std_init(&object->std, ce);
    object->std.handlers = &tracker_handlers;
    object_properties_init(&object->std, ce);
    return &object->std;
}

void trackerFreeObject(zend_object *object) {
    auto *self = trackerObjectFromZendObject(object);
    delete self->tracker;
    self->tracker = nullptr;
    zend_object_std_dtor(&self->std);
}

zend_object *trackerCloneObject(zend_object *object) {
    auto *source = trackerObjectFromZendObject(object);
    zend_object *clone = trackerCreateObject(object->ce);
    auto *target = trackerObjectFromZendObject(clone);
    if (source->tracker != nullptr) {
        try {
            target->tracker = new ortv::Tracker(*source->tracker);
        } catch (...) {
            delete target->tracker;
            target->tracker = nullptr;
            convertCppException();
        }
    }
    if (EG(exception) == nullptr) {
        zend_objects_clone_members(clone, object);
    }
    return clone;
}

static zend_object *buildTextRegion(const ortv::TextRegion &region) {
    zend_object *object = regionCreateObject(text_region_ce);
    try {
        regionObjectFromZendObject(object)->region = new ortv::TextRegion(region);
    } catch (...) {
        convertCppException();
    }
    return object;
}

static zend_object *buildTextLine(const ortv::OcrLine &line) {
    zend_object *object = lineCreateObject(text_line_ce);
    try {
        lineObjectFromZendObject(object)->line = new ortv::OcrLine(line);
    } catch (...) {
        convertCppException();
    }
    return object;
}

static void appendRegionQuad(zval *result, const ortv::TextRegion &region) {
    array_init(result);
    for (int32_t i = 0; i < 4; ++i) {
        zval pt;
        array_init(&pt);
        add_assoc_double(&pt, "x", region.quad[i].x);
        add_assoc_double(&pt, "y", region.quad[i].y);
        add_next_index_zval(result, &pt);
    }
}

static bool decodeIntoImage(zval *result, const uint8_t *data, size_t length,
                            std::string &error) {
    auto *self = imageObjectFromZendObject(Z_OBJ_P(result));
    ortv::DecodeLimits limits;
    ortv::ImageBuffer buffer;
    if (!ortv::decodeImage(data, length, limits, buffer, error)) {
        return false;
    }
    try {
        self->buffer = new ortv::ImageBuffer(std::move(buffer));
    } catch (const std::exception &e) {
        error = std::string("image allocation failed: ") + e.what();
        return false;
    } catch (...) {
        error = "image allocation failed";
        return false;
    }
    return true;
}

static void throwDecodeError(const std::string &message) {
    zend_throw_exception(decode_exception_ce, message.c_str(), 0);
}

/*
 * Unified C++ -> PHP boundary: rethrow the active C++ exception and map it to a
 * PHP exception so no bad_alloc / std::exception crosses a Zend method or
 * object callback.  Call only from a catch(...) handler.
 */
static void convertCppException() {
    try {
        throw;
    } catch (const ortv::DecodeError &e) {
        throwDecodeError(e.what());
    } catch (const std::bad_alloc &) {
        zend_throw_error(nullptr, "out of memory");
    } catch (const std::exception &e) {
        throwDecodeError(e.what());
    } catch (...) {
        throwDecodeError("unknown internal error");
    }
}

namespace {

struct BridgeOptions {
    int32_t dtype = PHP_ORT_TENSOR_FLOAT;
    int32_t layout = PHP_ORT_LAYOUT_NONE;
    size_t channels = 0;
    double scale = 1.0;
    std::vector<double> mean;
    std::vector<double> stdDev;
};

struct DetectorOptions {
    int32_t modelW = 640;
    int32_t modelH = 640;
    int32_t classes = 80;
    int32_t maxDet = 300;
    int32_t pad = 114;
    float conf = 0.25f;
    float iou = 0.45f;
    bool endToEnd = false;
};

bool parseShape(zval *zv, std::vector<int64_t> &shape, std::string &error) {
    if (Z_TYPE_P(zv) != IS_ARRAY) {
        error = "shape must be an array of integers";
        return false;
    }
    zval *entry;
    ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(zv), entry) {
        if (Z_TYPE_P(entry) != IS_LONG) {
            error = "shape entries must be integers";
            return false;
        }
        shape.push_back(Z_LVAL_P(entry));
    }
    ZEND_HASH_FOREACH_END();
    return true;
}

/* Verify a [1, channels, anchors] float32 head: rank 3, positive dims, byte
 * length divisible by sizeof(float) and equal to the shape element product,
 * with overflow-checked multiplication. */
bool validateHeadBytes(const std::vector<int64_t> &shape, size_t byteLen,
                       std::string &error) {
    if (shape.size() != 3) {
        error = "head shape must be [1, channels, anchors]";
        return false;
    }
    if (byteLen % sizeof(float) != 0) {
        error = "head byte size is not a whole number of float32";
        return false;
    }
    size_t elements = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            error = "head shape entries must be positive";
            return false;
        }
        const size_t d = static_cast<size_t>(dim);
        if (elements > std::numeric_limits<size_t>::max() / d) {
            error = "head shape overflows";
            return false;
        }
        elements *= d;
    }
    if (elements > std::numeric_limits<size_t>::max() / sizeof(float)) {
        error = "head byte size overflows";
        return false;
    }
    if (elements * sizeof(float) != byteLen) {
        error = "head byte size does not match shape";
        return false;
    }
    return true;
}

/* Shared integer option ceilings.  Model geometry feeds buffer sizing; count
 * ceilings bound NMS/result allocation; zero dimension is reserved for the
 * "auto" embedding dimension. */
constexpr int32_t kModelDimMin = 1;
constexpr int32_t kModelDimMax = 4096;
constexpr int32_t kCountMin = 1;
constexpr int32_t kCountMax = 100000;
constexpr int32_t kEmbedDimMax = 100000;
constexpr int32_t kPadMin = 0;
constexpr int32_t kPadMax = 255;
constexpr int32_t kOffsetMax = 4096;
constexpr int32_t kPixelMax = 4096;

bool parseDetectorOptions(zval *zv, DetectorOptions &opts, std::string &error) {
    if (zv == nullptr || Z_TYPE_P(zv) == IS_NULL) {
        return true;
    }
    if (Z_TYPE_P(zv) != IS_ARRAY) {
        error = "options must be an array";
        return false;
    }
    HashTable *ht = Z_ARRVAL_P(zv);

    auto bounded = [&](const char *key, zval *v, int32_t def, int32_t lo,
                       int32_t hi, int32_t &out) -> bool {
        const zend_long lv = v == nullptr ? def : zval_get_long(v);
        if (lv < lo || lv > hi) {
            error = std::string(key) + " must be in [" +
                    std::to_string(lo) + ", " + std::to_string(hi) + "]";
            return false;
        }
        out = static_cast<int32_t>(lv);
        return true;
    };

    zval *modelW = zend_hash_str_find(ht, "modelW", sizeof("modelW") - 1);
    zval *modelH = zend_hash_str_find(ht, "modelH", sizeof("modelH") - 1);
    zval *classes = zend_hash_str_find(ht, "classes", sizeof("classes") - 1);
    zval *maxDet = zend_hash_str_find(ht, "maxDet", sizeof("maxDet") - 1);
    zval *pad = zend_hash_str_find(ht, "pad", sizeof("pad") - 1);
    zval *conf = zend_hash_str_find(ht, "conf", sizeof("conf") - 1);
    zval *iou = zend_hash_str_find(ht, "iou", sizeof("iou") - 1);
    zval *e2e = zend_hash_str_find(ht, "endToEnd", sizeof("endToEnd") - 1);

    if (!bounded("modelW", modelW, opts.modelW, kModelDimMin, kModelDimMax,
                 opts.modelW) ||
        !bounded("modelH", modelH, opts.modelH, kModelDimMin, kModelDimMax,
                 opts.modelH) ||
        !bounded("classes", classes, opts.classes, kCountMin, kCountMax,
                 opts.classes) ||
        !bounded("maxDet", maxDet, opts.maxDet, kCountMin, kCountMax,
                 opts.maxDet) ||
        !bounded("pad", pad, opts.pad, kPadMin, kPadMax, opts.pad)) {
        return false;
    }
    if (conf != nullptr) opts.conf = static_cast<float>(zval_get_double(conf));
    if (iou != nullptr) opts.iou = static_cast<float>(zval_get_double(iou));
    if (e2e != nullptr) opts.endToEnd = zend_is_true(e2e);

    if (!std::isfinite(opts.conf) || opts.conf < 0.0f || opts.conf > 1.0f) {
        error = "conf must be a finite value in [0, 1]";
        return false;
    }
    if (!std::isfinite(opts.iou) || opts.iou < 0.0f || opts.iou > 1.0f) {
        error = "iou must be a finite value in [0, 1]";
        return false;
    }
    return true;
}

zend_long optLong(zval *opts, const char *key, zend_long def) {
    if (opts == nullptr || Z_TYPE_P(opts) != IS_ARRAY) return def;
    zval *v = zend_hash_str_find(Z_ARRVAL_P(opts), key, std::strlen(key));
    return v == nullptr ? def : zval_get_long(v);
}

/* Shared upper/lower bound for integer option values that feed buffer sizing
 * or model geometry; prevents an unbounded optLong from reaching an int32
 * cast or an allocation.  Returns false and fills `error` instead of raising
 * a pending PHP exception, so the rejected value never flows into the
 * caller's sizing math. */
static bool optBoundedInt32(zval *opts, const char *key, int32_t def,
                            int32_t min, int32_t max, int32_t &out,
                            std::string &error) {
    zend_long v = optLong(opts, key, def);
    if (v < min || v > max) {
        error = std::string(key) + " must be in [" +
                std::to_string(min) + ", " + std::to_string(max) + "]";
        return false;
    }
    out = static_cast<int32_t>(v);
    return true;
}

double optDouble(zval *opts, const char *key, double def) {
    if (opts == nullptr || Z_TYPE_P(opts) != IS_ARRAY) return def;
    zval *v = zend_hash_str_find(Z_ARRVAL_P(opts), key, std::strlen(key));
    return v == nullptr ? def : zval_get_double(v);
}

/* Score/IoU thresholds must be finite and in [0, 1]; a NaN threshold would
 * make every anchor a candidate and degrade NMS to O(n²). */
static bool optFiniteScore(zval *opts, const char *key, double def, float &out,
                           const char *label, std::string &error) {
    double v = optDouble(opts, key, def);
    if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
        error = std::string(label) + " must be a finite value in [0, 1]";
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

bool shapeElementCount(const std::vector<int64_t> &shape, size_t &elements,
                       std::string &error);

bool floatBufferOk(const std::vector<int64_t> &shape, size_t byteLen,
                   size_t &floats, std::string &error) {
    if (byteLen % sizeof(float) != 0) {
        error = "head byte size is not a whole number of float32";
        return false;
    }
    size_t elements = 0;
    if (!shapeElementCount(shape, elements, error)) {
        return false;
    }
    floats = byteLen / sizeof(float);
    if (floats != elements) {
        error = "head byte size does not match shape";
        return false;
    }
    return true;
}

/* Overflow-safe product of all shape axes; rejects non-positive dims and a
 * product that wraps size_t. */
bool shapeElementCount(const std::vector<int64_t> &shape, size_t &elements,
                       std::string &error) {
    elements = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            error = "head shape entries must be positive";
            return false;
        }
        const size_t d = static_cast<size_t>(dim);
        if (elements > std::numeric_limits<size_t>::max() / d) {
            error = "head shape overflows";
            return false;
        }
        elements *= d;
    }
    return true;
}

/* Letterbox scale override must be finite and positive; otherwise fall back to
 * the default so inverse mapping never divides by zero or NaN. */
static double optScale(zval *opts, double def) {
    double v = optDouble(opts, "scale", def);
    return (!std::isfinite(v) || v <= 0.0) ? def : v;
}

ortv::LetterboxGeo geoFromOptions(zval *options, int32_t modelW, int32_t modelH) {
    ortv::LetterboxGeo geo;
    std::string err;
    int32_t srcW, srcH, padX, padY;
    if (!optBoundedInt32(options, "imageW", modelW, kModelDimMin, kModelDimMax,
                          srcW, err) ||
        !optBoundedInt32(options, "imageH", modelH, kModelDimMin, kModelDimMax,
                          srcH, err) ||
        !optBoundedInt32(options, "padX", 0, kPadMin, kOffsetMax, padX, err) ||
        !optBoundedInt32(options, "padY", 0, kPadMin, kOffsetMax, padY, err)) {
        throw ortv::DecodeError(err);
    }
    geo.srcW = srcW;
    geo.srcH = srcH;
    geo.dstW = modelW;
    geo.dstH = modelH;
    geo.scale = static_cast<float>(optScale(options, 1.0));
    geo.padX = padX;
    geo.padY = padY;
    return geo;
}

ortv::YoloDecodeOptions yoloOptions(const DetectorOptions &dopts) {
    ortv::YoloDecodeOptions o;
    o.confThresh = dopts.conf;
    o.iouThresh = dopts.iou;
    o.maxDet = dopts.maxDet;
    o.expectedClasses = dopts.classes;
    o.endToEnd = dopts.endToEnd;
    return o;
}

void fillAbiOptions(const BridgeOptions &opts, php_ort_tensor_options_v1 &abi);

struct OcrDetectOptions {
    int32_t modelW = 640;
    int32_t modelH = 640;
    int32_t pad = 114;
    int32_t minSize = 3;
    int32_t maxDet = 300;
    float conf = 0.3f;
    float unclipRatio = 1.5f;
};

struct OcrRecognizeOptions {
    int32_t height = 48;
    int32_t width = 0;
    int32_t minWidth = 320;
    int32_t maxWidth = 4096;
    int32_t blankIndex = 0;
    bool softmax = false;
    float scale = 1.0f / 255.0f;
    std::vector<float> mean{0.5f, 0.5f, 0.5f};
    std::vector<float> stdDev{0.5f, 0.5f, 0.5f};
    float minScore = 0.0f;
};

struct OcrClassifierConfig {
    zval *session = nullptr;
    std::vector<std::string> labels;
    int32_t width = 196;
    int32_t height = 48;
    bool softmax = true;
    bool active = false;
    float minScore = 0.0f;
    int32_t minSize = 0;
};

std::array<ortv::QuadPoint, 4> rotateQuad180(
    const std::array<ortv::QuadPoint, 4> &q) {
    return {{q[2], q[3], q[0], q[1]}};
}

bool parseCharset(zval *zv, std::vector<std::string> &charset,
                  std::string &error) {
    if (zv == nullptr || Z_TYPE_P(zv) != IS_ARRAY) {
        error = "charset must be an array";
        return false;
    }
    zval *entry;
    ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(zv), entry) {
        if (Z_TYPE_P(entry) != IS_STRING) {
            error = "charset entries must be strings";
            return false;
        }
        charset.push_back(ZSTR_VAL(Z_STR_P(entry)));
    }
    ZEND_HASH_FOREACH_END();
    return true;
}

bool parseRegionQuad(zval *region, std::array<ortv::QuadPoint, 4> &quad,
                     std::string &error) {
    if (region != nullptr && Z_TYPE_P(region) == IS_OBJECT &&
        Z_OBJCE_P(region) == text_region_ce) {
        auto *inner = regionObjectFromZendObject(Z_OBJ_P(region));
        if (inner->region == nullptr) {
            error = "region object is empty";
            return false;
        }
        quad = inner->region->quad;
        return true;
    }
    if (region == nullptr || Z_TYPE_P(region) != IS_ARRAY) {
        error = "regions entries must be TextRegion objects or arrays";
        return false;
    }
    HashTable *ht = Z_ARRVAL_P(region);
    zval *q = zend_hash_str_find(ht, "quad", sizeof("quad") - 1);
    if (q != nullptr && Z_TYPE_P(q) == IS_ARRAY) {
        if (Z_ARRVAL_P(q)->nNumOfElements != 4) {
            error = "quad must have four points";
            return false;
        }
        int32_t i = 0;
        zval *pt;
        ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(q), pt) {
            if (Z_TYPE_P(pt) != IS_ARRAY) {
                error = "quad points must be arrays";
                return false;
            }
            zval *xv = zend_hash_str_find(Z_ARRVAL_P(pt), "x", 1);
            zval *yv = zend_hash_str_find(Z_ARRVAL_P(pt), "y", 1);
            if (xv == nullptr || yv == nullptr) {
                error = "quad point needs x and y";
                return false;
            }
            quad[i++] = {static_cast<float>(zval_get_double(xv)),
                         static_cast<float>(zval_get_double(yv))};
        }
        ZEND_HASH_FOREACH_END();
        return true;
    }

    zval *x1 = zend_hash_str_find(ht, "x1", sizeof("x1") - 1);
    zval *y1 = zend_hash_str_find(ht, "y1", sizeof("y1") - 1);
    zval *x2 = zend_hash_str_find(ht, "x2", sizeof("x2") - 1);
    zval *y2 = zend_hash_str_find(ht, "y2", sizeof("y2") - 1);
    if (x1 == nullptr || y1 == nullptr || x2 == nullptr || y2 == nullptr) {
        error = "region needs a quad or x1/y1/x2/y2 bounds";
        return false;
    }
    const float bx1 = static_cast<float>(zval_get_double(x1));
    const float by1 = static_cast<float>(zval_get_double(y1));
    const float bx2 = static_cast<float>(zval_get_double(x2));
    const float by2 = static_cast<float>(zval_get_double(y2));
    quad = {{ortv::QuadPoint{bx1, by1}, ortv::QuadPoint{bx2, by1},
             ortv::QuadPoint{bx2, by2}, ortv::QuadPoint{bx1, by2}}};
    return true;
}

bool parseFaceRegion(zval *region, ortv::FaceLandmarks &landmarks,
                     float &boxX0, float &boxY0, float &boxX1, float &boxY1,
                     bool &hasBox, double &score, bool &hasScore,
                     std::string &error) {
    hasBox = false;
    hasScore = false;
    if (region == nullptr || Z_TYPE_P(region) != IS_ARRAY) {
        error = "face entry must be an array";
        return false;
    }
    HashTable *ht = Z_ARRVAL_P(region);

    bool haveLandmarks = false;
    zval *lm = zend_hash_str_find(ht, "landmarks", sizeof("landmarks") - 1);
    if (lm != nullptr && Z_TYPE_P(lm) == IS_ARRAY) {
        if (Z_ARRVAL_P(lm)->nNumOfElements != 5) {
            error = "landmarks must have five points";
            return false;
        }
        int32_t i = 0;
        zval *pt;
        ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(lm), pt) {
            if (Z_TYPE_P(pt) != IS_ARRAY) {
                error = "landmark must be an array";
                return false;
            }
            zval *xv = zend_hash_str_find(Z_ARRVAL_P(pt), "x", 1);
            zval *yv = zend_hash_str_find(Z_ARRVAL_P(pt), "y", 1);
            if (xv == nullptr || yv == nullptr) {
                error = "landmark needs x and y";
                return false;
            }
            landmarks[i++] = {static_cast<float>(zval_get_double(xv)),
                              static_cast<float>(zval_get_double(yv))};
        }
        ZEND_HASH_FOREACH_END();
        haveLandmarks = true;
    } else {
        zval *kp = zend_hash_str_find(ht, "keypoints", sizeof("keypoints") - 1);
        if (kp != nullptr && Z_TYPE_P(kp) == IS_ARRAY) {
            std::vector<ortv::FaceNamedPoint> named;
            zval *kv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(kp), kv) {
                if (Z_TYPE_P(kv) != IS_ARRAY) {
                    error = "keypoint must be an array";
                    return false;
                }
                HashTable *kt = Z_ARRVAL_P(kv);
                zval *xv = zend_hash_str_find(kt, "x", 1);
                zval *yv = zend_hash_str_find(kt, "y", 1);
                zval *nv = zend_hash_str_find(kt, "name", sizeof("name") - 1);
                if (xv == nullptr || yv == nullptr || nv == nullptr ||
                    Z_TYPE_P(nv) != IS_STRING) {
                    error = "keypoint needs x, y and name";
                    return false;
                }
                named.push_back({{static_cast<float>(zval_get_double(xv)),
                                  static_cast<float>(zval_get_double(yv))},
                                 Z_STRVAL_P(nv)});
            }
            ZEND_HASH_FOREACH_END();
            auto derived = ortv::faceLandmarksFromKeypoints(named);
            if (derived) {
                landmarks = *derived;
                haveLandmarks = true;
            }
        }
    }

    zval *box = zend_hash_str_find(ht, "box", sizeof("box") - 1);
    HashTable *bt = (box != nullptr && Z_TYPE_P(box) == IS_ARRAY)
                        ? Z_ARRVAL_P(box)
                        : ht;
    auto find = [&](HashTable *t, const char *k) -> zval * {
        return zend_hash_str_find(t, k, std::strlen(k));
    };
    zval *x0 = find(bt, "x0"), *y0 = find(bt, "y0");
    zval *x1 = find(bt, "x1"), *y1 = find(bt, "y1");
    zval *x2 = find(bt, "x2"), *y2 = find(bt, "y2");
    zval *x = find(bt, "x"), *y = find(bt, "y");
    zval *w = find(bt, "width"), *h = find(bt, "height");

    bool boxOk = false;
    if (x0 != nullptr && y0 != nullptr && x1 != nullptr && y1 != nullptr) {
        boxX0 = static_cast<float>(zval_get_double(x0));
        boxY0 = static_cast<float>(zval_get_double(y0));
        boxX1 = static_cast<float>(zval_get_double(x1));
        boxY1 = static_cast<float>(zval_get_double(y1));
        boxOk = true;
    } else if (x1 != nullptr && y1 != nullptr && x2 != nullptr && y2 != nullptr) {
        boxX0 = static_cast<float>(zval_get_double(x1));
        boxY0 = static_cast<float>(zval_get_double(y1));
        boxX1 = static_cast<float>(zval_get_double(x2));
        boxY1 = static_cast<float>(zval_get_double(y2));
        boxOk = true;
    } else if (x != nullptr && y != nullptr && w != nullptr && h != nullptr) {
        const float bx = static_cast<float>(zval_get_double(x));
        const float by = static_cast<float>(zval_get_double(y));
        boxX0 = bx;
        boxY0 = by;
        boxX1 = bx + static_cast<float>(zval_get_double(w));
        boxY1 = by + static_cast<float>(zval_get_double(h));
        boxOk = true;
    }
    hasBox = boxOk;

    if (!haveLandmarks) {
        if (!boxOk) {
            error = "face needs five landmarks, named keypoints or a box";
            return false;
        }
        landmarks = ortv::faceLandmarksFromBox(boxX0, boxY0, boxX1, boxY1);
    }

    zval *sv = zend_hash_str_find(ht, "score", sizeof("score") - 1);
    if (sv != nullptr) {
        score = zval_get_double(sv);
        hasScore = true;
    }
    return true;
}

void clampQuad(std::array<ortv::QuadPoint, 4> &quad, int32_t width,
               int32_t height) {
    const float maxX = static_cast<float>(width - 1);
    const float maxY = static_cast<float>(height - 1);
    for (ortv::QuadPoint &p : quad) {
        p.x = std::clamp(p.x, 0.0f, maxX);
        p.y = std::clamp(p.y, 0.0f, maxY);
    }
}

double edgeLength(const ortv::QuadPoint &a, const ortv::QuadPoint &b) {
    return std::hypot(b.x - a.x, b.y - a.y);
}

ortv::QuadPoint lerpPoint(const ortv::QuadPoint &a, const ortv::QuadPoint &b,
                          double t) {
    return ortv::QuadPoint{
        static_cast<float>(a.x + (b.x - a.x) * t),
        static_cast<float>(a.y + (b.y - a.y) * t)};
}

bool runSessionRaw(zval *sessionZ, const void *data, size_t bytes,
                   const std::vector<int64_t> &shape, const BridgeOptions &opts,
                   std::vector<float> &head, std::vector<int64_t> &outShape,
                   std::string &error) {
    php_ort_tensor_options_v1 abi;
    fillAbiOptions(opts, abi);

    ortv::CoreChainResult chain = ortv::runOnBuffer(
        sessionZ, data, bytes, shape.data(), shape.size(), &abi);

    if (!chain.runOk || chain.outputs.empty() || !chain.bytesOk) {
        error = chain.error.empty() ? "inference failed" : chain.error;
        return false;
    }
    const ortv::CoreOutput &out = chain.outputs[0];
    if (!out.valid) {
        error = chain.error.empty() ? "inference output is unreadable"
                                    : chain.error;
        return false;
    }
    if (out.dtype != PHP_ORT_TENSOR_FLOAT) {
        error = "model output dtype must be float32";
        return false;
    }
    if (out.shape.empty() || out.shape[0] != 1) {
        error = "model output batch must be 1";
        return false;
    }
    if (out.bytes.size() % sizeof(float) != 0) {
        error = "output byte size is not a whole number of float32";
        return false;
    }
    head.resize(out.bytes.size() / sizeof(float));
    std::memcpy(head.data(), out.bytes.data(), out.bytes.size());
    outShape = out.shape;
    return true;
}

bool runSessionHead(zval *sessionZ, const std::vector<float> &data,
                    int32_t height, int32_t width, std::vector<float> &head,
                    std::vector<int64_t> &shape, std::string &error) {
    BridgeOptions bopts;
    bopts.dtype = PHP_ORT_TENSOR_FLOAT;
    bopts.layout = PHP_ORT_LAYOUT_NONE;
    bopts.channels = 3;

    std::vector<int64_t> inputShape = {1, 3, height, width};
    return runSessionRaw(sessionZ, data.data(), data.size() * sizeof(float),
                         inputShape, bopts, head, shape, error);
}

bool runSessionBatchHead(zval *sessionZ, const std::vector<float> &data,
                         int32_t batch, int32_t height, int32_t width,
                         std::vector<float> &head,
                         std::vector<int64_t> &shape, std::string &error) {
    BridgeOptions bopts;
    bopts.dtype = PHP_ORT_TENSOR_FLOAT;
    bopts.layout = PHP_ORT_LAYOUT_NONE;
    bopts.channels = 3;
    php_ort_tensor_options_v1 abi;
    fillAbiOptions(bopts, abi);

    std::vector<int64_t> inputShape = {batch, 3, height, width};
    ortv::CoreChainResult chain = ortv::runOnBuffer(
        sessionZ, data.data(), data.size() * sizeof(float),
        inputShape.data(), inputShape.size(), &abi);

    if (!chain.runOk || chain.outputs.empty() || !chain.bytesOk) {
        error = chain.error.empty() ? "inference failed" : chain.error;
        return false;
    }
    const ortv::CoreOutput &out = chain.outputs[0];
    if (!out.valid) {
        error = chain.error.empty() ? "inference output is unreadable"
                                    : chain.error;
        return false;
    }
    if (out.dtype != PHP_ORT_TENSOR_FLOAT) {
        error = "model output dtype must be float32";
        return false;
    }
    if (out.shape.empty()) {
        error = "model output shape unavailable";
        return false;
    }
    if (out.bytes.size() % sizeof(float) != 0) {
        error = "output byte size is not a whole number of float32";
        return false;
    }
    head.resize(out.bytes.size() / sizeof(float));
    std::memcpy(head.data(), out.bytes.data(), out.bytes.size());
    shape = out.shape;
    return true;
}

void appendTextRegion(zval *rows, const ortv::TextRegion &region) {
    zval row;
    object_init_ex(&row, text_region_ce);
    try {
        regionObjectFromZendObject(Z_OBJ_P(&row))->region =
            new ortv::TextRegion(region);
    } catch (...) {
        zval_ptr_dtor(&row);
        convertCppException();
        return;
    }
    add_next_index_zval(rows, &row);
}

void appendTextLine(zval *rows, const ortv::OcrLine &line) {
    zval row;
    object_init_ex(&row, text_line_ce);
    try {
        lineObjectFromZendObject(Z_OBJ_P(&row))->line = new ortv::OcrLine(line);
    } catch (...) {
        zval_ptr_dtor(&row);
        convertCppException();
        return;
    }
    add_next_index_zval(rows, &row);
}

void fillAbiOptions(const BridgeOptions &opts,
                    php_ort_tensor_options_v1 &abi) {
    std::memset(&abi, 0, sizeof(abi));
    abi.struct_size = sizeof(abi);
    abi.abi_version = PHP_ORT_CORE_ABI_VERSION;
    abi.layout = opts.layout;
    abi.source_type = opts.dtype;
    abi.target_type = opts.dtype;
    abi.scale = opts.scale;
    abi.mean = opts.mean.empty() ? nullptr : opts.mean.data();
    abi.std = opts.stdDev.empty() ? nullptr : opts.stdDev.data();
    abi.channels = opts.channels;
}

void appendDetections(zval *rows, const ortv::DetectionResult &det) {
    array_init(rows);
    for (const auto &d : det.detections) {
        zval row;
        object_init_ex(&row, detection_ce);
        try {
            detectionObjectFromZendObject(Z_OBJ_P(&row))->det =
                new ortv::Detection(d);
        } catch (...) {
            zval_ptr_dtor(&row);
            convertCppException();
            return;
        }
        add_next_index_zval(rows, &row);
    }
}

}  // namespace

PHP_METHOD(OnnxRuntime_Vision_Image, fromBytes) {
    zend_string *data = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_STR(data)
    ZEND_PARSE_PARAMETERS_END();

    zval result;
    object_init_ex(&result, image_ce);
    std::string error;
    if (!decodeIntoImage(&result, reinterpret_cast<const uint8_t *>(ZSTR_VAL(data)),
                         ZSTR_LEN(data), error)) {
        zval_ptr_dtor(&result);
        throwDecodeError(error);
        RETURN_THROWS();
    }
    RETURN_ZVAL(&result, 0, 0);
}

PHP_METHOD(OnnxRuntime_Vision_Image, fromStream) {
    zval *stream_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(stream_z)
    ZEND_PARSE_PARAMETERS_END();

    php_stream *stream;
    php_stream_from_zval(stream, stream_z);

    try {
        ortv::DecodeLimits limits;
        std::vector<uint8_t> staging;
        uint8_t chunk[65536];
        while (!php_stream_eof(stream)) {
            ssize_t n = php_stream_read(stream, reinterpret_cast<char *>(chunk),
                                        sizeof(chunk));
            if (n < 0) {
                throwDecodeError("failed to read image stream");
                RETURN_THROWS();
            }
            if (n == 0) {
                break;
            }
            if (staging.size() + static_cast<size_t>(n) > limits.maxCompressedBytes) {
                throwDecodeError("compressed image exceeds " +
                                 std::to_string(limits.maxCompressedBytes) + " bytes");
                RETURN_THROWS();
            }
            staging.insert(staging.end(), chunk, chunk + n);
        }

        zval result;
        object_init_ex(&result, image_ce);
        std::string error;
        if (!decodeIntoImage(&result, staging.data(), staging.size(), error)) {
            zval_ptr_dtor(&result);
            throwDecodeError(error);
            RETURN_THROWS();
        }
        RETURN_ZVAL(&result, 0, 0);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Image, fromGd) {
    zval *gd_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(gd_z)
    ZEND_PARSE_PARAMETERS_END();

    zval result;
    object_init_ex(&result, image_ce);
    auto *self = imageObjectFromZendObject(Z_OBJ_P(&result));

    ortv::DecodeLimits limits;
    ortv::ImageBuffer *buffer = nullptr;
    try {
        buffer = new ortv::ImageBuffer();
        ortv::decodeFromGd(gd_z, limits, *buffer);
    } catch (...) {
        delete buffer;
        zval_ptr_dtor(&result);
        convertCppException();
        RETURN_THROWS();
    }
    self->buffer = buffer;
    RETURN_ZVAL(&result, 0, 0);
}

PHP_METHOD(OnnxRuntime_Vision_Image, fromImagick) {
    zval *imagick_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(imagick_z)
    ZEND_PARSE_PARAMETERS_END();

    zval result;
    object_init_ex(&result, image_ce);
    auto *self = imageObjectFromZendObject(Z_OBJ_P(&result));

    ortv::DecodeLimits limits;
    ortv::ImageBuffer *buffer = nullptr;
    try {
        buffer = new ortv::ImageBuffer();
        ortv::decodeFromImagick(imagick_z, limits, *buffer);
    } catch (const ortv::PendingPhpException &) {
        // The Imagick method raised a PHP exception; keep it pending and do not
        // wrap it in a decode failure.
        delete buffer;
        zval_ptr_dtor(&result);
        RETURN_THROWS();
    } catch (...) {
        delete buffer;
        zval_ptr_dtor(&result);
        if (EG(exception) == nullptr) {
            convertCppException();
        }
        RETURN_THROWS();
    }
    self->buffer = buffer;
    RETURN_ZVAL(&result, 0, 0);
}

PHP_METHOD(OnnxRuntime_Vision_Image, width) {
    auto *self = imageObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->buffer == nullptr) {
        RETURN_LONG(0);
    }
    RETURN_LONG(self->buffer->width);
}

PHP_METHOD(OnnxRuntime_Vision_Image, height) {
    auto *self = imageObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->buffer == nullptr) {
        RETURN_LONG(0);
    }
    RETURN_LONG(self->buffer->height);
}

PHP_METHOD(OnnxRuntime_Vision_Image, channels) {
    auto *self = imageObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->buffer == nullptr) {
        RETURN_LONG(0);
    }
    RETURN_LONG(self->buffer->channels);
}

PHP_METHOD(OnnxRuntime_Vision_Image, toRgb) {
    auto *self = imageObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->buffer == nullptr) {
        RETURN_EMPTY_STRING();
    }
    RETURN_STRINGL(reinterpret_cast<const char *>(self->buffer->data.get()),
                   self->buffer->byteSize());
}

PHP_METHOD(OnnxRuntime_Vision_Image, gdAvailable) {
    RETURN_BOOL(ortv::gdAdapterAvailable());
}

PHP_METHOD(OnnxRuntime_Vision_Image, imagickAvailable) {
    RETURN_BOOL(ortv::imagickAdapterAvailable());
}

PHP_METHOD(OnnxRuntime_Vision_Image, gifAvailable) {
    RETURN_BOOL(ortv::gifDecoderAvailable());
}

PHP_METHOD(OnnxRuntime_Vision_Image, avifAvailable) {
    RETURN_BOOL(ortv::avifDecoderAvailable());
}

PHP_METHOD(OnnxRuntime_Vision_Image, webpAvailable) {
    RETURN_BOOL(ortv::webpDecoderAvailable());
}

PHP_METHOD(OnnxRuntime_Vision_Detector, detect) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    DetectorOptions dopts;
    std::string error;
    if (!parseDetectorOptions(options_z, dopts, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::ModelInput input = ortv::letterboxRgb(
            *self->buffer, dopts.modelW, dopts.modelH, dopts.pad);

        BridgeOptions bopts;
    bopts.dtype = PHP_ORT_TENSOR_FLOAT;
    bopts.layout = PHP_ORT_LAYOUT_NONE;
    bopts.channels = 3;
    php_ort_tensor_options_v1 abi;
    fillAbiOptions(bopts, abi);

    std::vector<int64_t> shape = {1, 3, input.height, input.width};
    const size_t byteSize = input.data.size() * sizeof(float);
    ortv::CoreChainResult chain = ortv::runOnBuffer(
        session_z, input.data.data(), byteSize, shape.data(), shape.size(), &abi);

    if (!chain.runOk || chain.outputs.empty() || !chain.bytesOk) {
        throwDecodeError(chain.error.empty() ? "inference failed" : chain.error);
        RETURN_THROWS();
    }

    const ortv::CoreOutput &out = chain.outputs[0];
    if (!out.valid) {
        throwDecodeError(chain.error.empty() ? "inference output is unreadable"
                                              : chain.error);
        RETURN_THROWS();
    }
    if (out.dtype != PHP_ORT_TENSOR_FLOAT) {
        throwDecodeError("model output dtype must be float32");
        RETURN_THROWS();
    }
    if (out.shape.empty() || out.shape[0] != 1) {
        throwDecodeError("model output batch must be 1");
        RETURN_THROWS();
    }
    std::string headErr;
    if (!validateHeadBytes(out.shape, out.bytes.size(), headErr)) {
        throwDecodeError(headErr);
        RETURN_THROWS();
    }

    const int64_t dimA = out.shape[1];
    const int64_t dimB = out.shape[2];

    const size_t floats = out.bytes.size() / sizeof(float);
    std::vector<float> head(floats);
    std::memcpy(head.data(), out.bytes.data(), out.bytes.size());

    ortv::YoloDecodeOptions yopts = yoloOptions(dopts);
    ortv::DetectionResult det = ortv::decodeYoloHead(
        head.data(), dimA, dimB, yopts, input.geo);
    RETURN_OBJ(buildDetectionResult(det));
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Detector, letterboxInfo) {
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 2)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    DetectorOptions dopts;
    std::string error;
    if (!parseDetectorOptions(options_z, dopts, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::ModelInput input = ortv::letterboxRgb(
            *self->buffer, dopts.modelW, dopts.modelH, dopts.pad);

        array_init(return_value);
    add_assoc_long(return_value, "srcW", input.geo.srcW);
    add_assoc_long(return_value, "srcH", input.geo.srcH);
    add_assoc_long(return_value, "modelW", input.geo.dstW);
    add_assoc_long(return_value, "modelH", input.geo.dstH);
    add_assoc_double(return_value, "scale", input.geo.scale);
    add_assoc_long(return_value, "padX", input.geo.padX);
    add_assoc_long(return_value, "padY", input.geo.padY);
    add_assoc_long(return_value, "resizedW", input.geo.resizedW);
    add_assoc_long(return_value, "resizedH", input.geo.resizedH);
    add_assoc_double(return_value, "scaleX", input.geo.scaleX);
    add_assoc_double(return_value, "scaleY", input.geo.scaleY);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Detector, resizeRgb) {
    zval *image_z = nullptr;
    zend_long w = 0;
    zend_long h = 0;
    ZEND_PARSE_PARAMETERS_START(3, 3)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_LONG(w)
        Z_PARAM_LONG(h)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    if (w < kModelDimMin || w > kModelDimMax ||
        h < kModelDimMin || h > kModelDimMax) {
        throwDecodeError("resize: target dimension must be in [1, 4096]");
        RETURN_THROWS();
    }

    try {
        ortv::ImageBuffer out = ortv::resizeRgb(
            *self->buffer, static_cast<int32_t>(w), static_cast<int32_t>(h));
        RETURN_STRINGL(reinterpret_cast<const char *>(out.data.get()),
                       out.byteSize());
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Detector, decodeHead) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    DetectorOptions dopts;
    if (!parseDetectorOptions(options_z, dopts, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::LetterboxGeo geo =
            geoFromOptions(options_z, dopts.modelW, dopts.modelH);

    if (!validateHeadBytes(shape, ZSTR_LEN(bytes), error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    const int64_t dimA = shape[1];
    const int64_t dimB = shape[2];

    const size_t floats = ZSTR_LEN(bytes) / sizeof(float);
    std::vector<float> head(floats);
    std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));

    ortv::YoloDecodeOptions yopts = yoloOptions(dopts);
    ortv::DetectionResult det = ortv::decodeYoloHead(
        head.data(), dimA, dimB, yopts, geo);
    RETURN_OBJ(buildDetectionResult(det));
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Ocr, decodeRecognitionHead) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *charset_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(3, 4)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_ARRAY(charset_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    int64_t steps = 0;
    int64_t classes = 0;
    if (shape.size() == 3 && shape[0] == 1) {
        steps = shape[1];
        classes = shape[2];
    } else if (shape.size() == 2) {
        steps = shape[0];
        classes = shape[1];
    } else {
        throwDecodeError("recognition head shape must be [1, T, C] or [T, C]");
        RETURN_THROWS();
    }
    if (steps <= 0 || classes <= 0) {
        throwDecodeError("recognition head axes must be positive");
        RETURN_THROWS();
    }

    size_t floats = 0;
    if (!floatBufferOk(shape, ZSTR_LEN(bytes), floats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    std::vector<std::string> charset;
    zval *entry;
    ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(charset_z), entry) {
        if (Z_TYPE_P(entry) != IS_STRING) {
            throwDecodeError("charset entries must be strings");
            RETURN_THROWS();
        }
        charset.push_back(ZSTR_VAL(Z_STR_P(entry)));
    }
    ZEND_HASH_FOREACH_END();

    ortv::CtcOptions ctc;
    if (!optBoundedInt32(options_z, "blankIndex", ctc.blankIndex, 0,
                          kEmbedDimMax, ctc.blankIndex, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *soft = zend_hash_str_find(Z_ARRVAL_P(options_z), "softmax",
                                        sizeof("softmax") - 1);
        if (soft != nullptr) {
            ctc.softmax = zend_is_true(soft);
        }
    }

    try {
        std::vector<float> head(floats);
        std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        ortv::Recognition rec =
            ortv::decodeCtc(head.data(), steps, classes, charset, ctc);

        array_init(return_value);
        add_assoc_stringl(return_value, "text", rec.text.c_str(),
                           rec.text.size());
        add_assoc_double(return_value, "score", rec.score);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Ocr, decodeDbHead) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    int64_t height = 0;
    int64_t width = 0;
    if (shape.size() == 4 && shape[0] == 1 && shape[1] == 1) {
        height = shape[2];
        width = shape[3];
    } else if (shape.size() == 3 && shape[0] == 1) {
        height = shape[1];
        width = shape[2];
    } else {
        throwDecodeError("DB map shape must be [1, 1, H, W] or [1, H, W]");
        RETURN_THROWS();
    }
    if (height <= 0 || width <= 0) {
        throwDecodeError("DB map axes must be positive");
        RETURN_THROWS();
    }

    size_t floats = 0;
    if (!floatBufferOk(shape, ZSTR_LEN(bytes), floats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::DbDetectionOptions db;
    if (!optFiniteScore(options_z, "conf", db.scoreThreshold,
                        db.scoreThreshold, "conf", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    double unclip = optDouble(options_z, "unclipRatio", db.unclipRatio);
    if (!std::isfinite(unclip) || unclip <= 0.0) {
        throwDecodeError("unclipRatio must be a finite positive value");
        RETURN_THROWS();
    }
    db.unclipRatio = static_cast<float>(unclip);
    if (!optBoundedInt32(options_z, "minSize", db.minSize, kCountMin,
                          kPixelMax, db.minSize, error) ||
        !optBoundedInt32(options_z, "maxDet", db.maxDetections, kCountMin,
                          kCountMax, db.maxDetections, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::LetterboxGeo geo;
    try {
        geo = geoFromOptions(options_z, static_cast<int32_t>(width),
                             static_cast<int32_t>(height));
        std::vector<float> map(floats);
        std::memcpy(map.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        std::vector<ortv::TextRegion> regions =
            detectPaddleDb(map.data(), height, width, geo, db);

        array_init(return_value);
        for (const ortv::TextRegion &r : regions) {
            zval row;
            array_init(&row);
            add_assoc_double(&row, "x1", r.x1);
            add_assoc_double(&row, "y1", r.y1);
            add_assoc_double(&row, "x2", r.x2);
            add_assoc_double(&row, "y2", r.y2);
            add_assoc_double(&row, "score", r.score);

            zval quad;
            array_init(&quad);
            for (int32_t i = 0; i < 4; ++i) {
                zval pt;
                array_init(&pt);
                add_assoc_double(&pt, "x", r.quad[i].x);
                add_assoc_double(&pt, "y", r.quad[i].y);
                add_next_index_zval(&quad, &pt);
            }
            add_assoc_zval(&row, "quad", &quad);
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Ocr, classifyHead) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *labels_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(3, 4)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_ARRAY(labels_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    int64_t count = 0;
    if (shape.size() == 1) {
        count = shape[0];
    } else if (shape.size() == 2 && shape[0] == 1) {
        count = shape[1];
    } else {
        throwDecodeError("classifier head shape must be [N] or [1, N]");
        RETURN_THROWS();
    }
    if (count <= 0) {
        throwDecodeError("classifier head axis must be positive");
        RETURN_THROWS();
    }
    if (ZSTR_LEN(bytes) % sizeof(float) != 0) {
        throwDecodeError("head byte size is not a whole number of float32");
        RETURN_THROWS();
    }
    const size_t floats = ZSTR_LEN(bytes) / sizeof(float);
    if (floats != static_cast<size_t>(count)) {
        throwDecodeError("head byte size does not match shape");
        RETURN_THROWS();
    }

    std::vector<std::string> labels;
    if (!parseCharset(labels_z, labels, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::ClassifyOptions copts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *soft = zend_hash_str_find(Z_ARRVAL_P(options_z), "softmax",
                                        sizeof("softmax") - 1);
        copts.softmax = soft == nullptr ? copts.softmax : zend_is_true(soft);
    }

    try {
        std::vector<float> head(floats);
        std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        ortv::Classification c =
            ortv::classifyTop(head.data(), count, labels, copts);

        array_init(return_value);
        add_assoc_long(return_value, "index", c.index);
        add_assoc_double(return_value, "score", c.score);
        add_assoc_stringl(return_value, "label", labels[c.index].c_str(),
                          labels[c.index].size());
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Classifier, classify) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *labels_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(3, 4)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_ARRAY(labels_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    int64_t count = 0;
    if (shape.size() == 1) {
        count = shape[0];
    } else if (shape.size() == 2 && shape[0] == 1) {
        count = shape[1];
    } else {
        throwDecodeError("classifier head shape must be [N] or [1, N]");
        RETURN_THROWS();
    }
    if (count <= 0) {
        throwDecodeError("classifier head axis must be positive");
        RETURN_THROWS();
    }
    if (ZSTR_LEN(bytes) % sizeof(float) != 0) {
        throwDecodeError("head byte size is not a whole number of float32");
        RETURN_THROWS();
    }
    const size_t floats = ZSTR_LEN(bytes) / sizeof(float);
    if (floats != static_cast<size_t>(count)) {
        throwDecodeError("head byte size does not match shape");
        RETURN_THROWS();
    }

    std::vector<std::string> labels;
    if (!parseCharset(labels_z, labels, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::ClassifyOptions copts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *soft = zend_hash_str_find(Z_ARRVAL_P(options_z), "softmax",
                                        sizeof("softmax") - 1);
        copts.softmax = soft == nullptr ? copts.softmax : zend_is_true(soft);
    }
    std::string optErr;
    if (!optBoundedInt32(options_z, "topK", copts.topK, kCountMin, kCountMax,
                          copts.topK, optErr)) {
        throwDecodeError(optErr);
        RETURN_THROWS();
    }

    try {
        std::vector<float> head(floats);
        std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        std::vector<ortv::Classification> results =
            ortv::classifyTopK(head.data(), count, labels, copts);

        array_init(return_value);
        for (const ortv::Classification &c : results) {
            zval row;
            array_init(&row);
            add_assoc_long(&row, "index", c.index);
            add_assoc_double(&row, "score", c.score);
            add_assoc_stringl(&row, "label", labels[c.index].c_str(),
                              labels[c.index].size());
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Classifier, predict) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *labels_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(3, 4)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_ARRAY(labels_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::vector<std::string> labels;
    std::string err;
    if (!parseCharset(labels_z, labels, err)) {
        throwDecodeError(err);
        RETURN_THROWS();
    }

    int32_t modelW, modelH, shortest;
    if (!optBoundedInt32(options_z, "width", 224, 1, 4096, modelW, err) ||
        !optBoundedInt32(options_z, "height", 224, 1, 4096, modelH, err) ||
        !optBoundedInt32(options_z, "shortest", 256, 1, 4096, shortest, err)) {
        throwDecodeError(err);
        RETURN_THROWS();
    }

    ortv::WarpNormalize norm;
    norm.scale = static_cast<float>(optDouble(options_z, "scale", 1.0 / 255.0));
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *mean = zend_hash_str_find(Z_ARRVAL_P(options_z), "mean",
                                        sizeof("mean") - 1);
        if (mean != nullptr && Z_TYPE_P(mean) == IS_ARRAY &&
            Z_ARRVAL_P(mean)->nNumOfElements == 3) {
            norm.mean.clear();
            zval *mv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(mean), mv) {
                norm.mean.push_back(static_cast<float>(zval_get_double(mv)));
            }
            ZEND_HASH_FOREACH_END();
        }
        zval *sd = zend_hash_str_find(Z_ARRVAL_P(options_z), "std",
                                      sizeof("std") - 1);
        if (sd != nullptr && Z_TYPE_P(sd) == IS_ARRAY &&
            Z_ARRVAL_P(sd)->nNumOfElements == 3) {
            norm.stdDev.clear();
            zval *sv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sd), sv) {
                norm.stdDev.push_back(static_cast<float>(zval_get_double(sv)));
            }
            ZEND_HASH_FOREACH_END();
        }
    }

    ortv::ClassifyOptions copts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *soft = zend_hash_str_find(Z_ARRVAL_P(options_z), "softmax",
                                        sizeof("softmax") - 1);
        copts.softmax = soft == nullptr ? copts.softmax : zend_is_true(soft);
    }
    if (!optBoundedInt32(options_z, "topK", copts.topK, kCountMin, kCountMax,
                          copts.topK, err)) {
        throwDecodeError(err);
        RETURN_THROWS();
    }

    try {
        ortv::ImageBuffer resized = shortest > 0
            ? ortv::classifierCrop(*self->buffer, shortest, modelW, modelH)
            : ortv::resizeRgb(*self->buffer, modelW, modelH);
        ortv::WarpTensor tensor = ortv::flattenRgb(resized, norm);

        std::vector<float> head;
        std::vector<int64_t> shape;
        if (!runSessionHead(session_z, tensor.data, tensor.height, tensor.width,
                            head, shape, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }

        int64_t count = 0;
        if (shape.size() == 1) {
            count = shape[0];
        } else if (shape.size() == 2 && shape[0] == 1) {
            count = shape[1];
        } else {
            throwDecodeError("classifier head shape must be [N] or [1, N]");
            RETURN_THROWS();
        }
        if (count <= 0) {
            throwDecodeError("classifier head axis must be positive");
            RETURN_THROWS();
        }
        if (head.size() != static_cast<size_t>(count)) {
            throwDecodeError("classifier head byte size does not match shape");
            RETURN_THROWS();
        }

        std::vector<ortv::Classification> rows =
            ortv::classifyTopK(head.data(), count, labels, copts);
        array_init(return_value);
        for (const ortv::Classification &c : rows) {
            zval row;
            array_init(&row);
            add_assoc_long(&row, "index", c.index);
            add_assoc_double(&row, "score", c.score);
            add_assoc_stringl(&row, "label", labels[c.index].c_str(),
                              labels[c.index].size());
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Embedder, vector) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    size_t floats = 0;
    if (!floatBufferOk(shape, ZSTR_LEN(bytes), floats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::EmbeddingOptions eopts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *pool = zend_hash_str_find(Z_ARRVAL_P(options_z), "pooling",
                                        sizeof("pooling") - 1);
        if (pool != nullptr && Z_TYPE_P(pool) == IS_STRING) {
            std::string mode(Z_STRVAL_P(pool));
            if (mode == "none") eopts.pooling = ortv::EmbeddingPooling::None;
            else if (mode == "mean") eopts.pooling = ortv::EmbeddingPooling::Mean;
            else if (mode == "cls") eopts.pooling = ortv::EmbeddingPooling::Cls;
            else {
                throwDecodeError("pooling must be none, mean or cls");
                RETURN_THROWS();
            }
        }
        zval *norm = zend_hash_str_find(Z_ARRVAL_P(options_z), "normalize",
                                        sizeof("normalize") - 1);
        if (norm != nullptr) eopts.normalize = zend_is_true(norm);
        std::string dimErr;
        if (!optBoundedInt32(options_z, "dimensions", eopts.dimensions, 0,
                              kEmbedDimMax, eopts.dimensions, dimErr)) {
            throwDecodeError(dimErr);
            RETURN_THROWS();
        }
        zval *layout = zend_hash_str_find(Z_ARRVAL_P(options_z), "layout",
                                          sizeof("layout") - 1);
        if (layout != nullptr && Z_TYPE_P(layout) == IS_STRING) {
            const char *order = Z_STRVAL_P(layout);
            if (std::strcmp(order, "nchw") == 0) eopts.nchw = true;
            else if (std::strcmp(order, "nhwc") == 0) eopts.nchw = false;
            else {
                throwDecodeError("layout must be nchw or nhwc");
                RETURN_THROWS();
            }
        }
    }

    try {
        std::vector<float> head(floats);
        std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        std::vector<float> vec = ortv::reduceEmbedding(head.data(), shape, eopts);

        array_init(return_value);
        add_assoc_long(return_value, "dimensions", static_cast<zend_long>(vec.size()));
        zval data;
        array_init(&data);
        for (float v : vec) add_next_index_double(&data, v);
        add_assoc_zval(return_value, "data", &data);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Embedder, embed) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::string optErr;
    int32_t modelW, modelH;
    if (!optBoundedInt32(options_z, "width", 224, 1, 4096, modelW, optErr) ||
        !optBoundedInt32(options_z, "height", 224, 1, 4096, modelH, optErr)) {
        throwDecodeError(optErr);
        RETURN_THROWS();
    }

    ortv::WarpNormalize norm;
    norm.scale = static_cast<float>(optDouble(options_z, "scale", 1.0 / 255.0));
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *mean = zend_hash_str_find(Z_ARRVAL_P(options_z), "mean",
                                        sizeof("mean") - 1);
        if (mean != nullptr && Z_TYPE_P(mean) == IS_ARRAY &&
            Z_ARRVAL_P(mean)->nNumOfElements == 3) {
            zval *mv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(mean), mv) {
                norm.mean.push_back(static_cast<float>(zval_get_double(mv)));
            }
            ZEND_HASH_FOREACH_END();
        }
        zval *sd = zend_hash_str_find(Z_ARRVAL_P(options_z), "std",
                                      sizeof("std") - 1);
        if (sd != nullptr && Z_TYPE_P(sd) == IS_ARRAY &&
            Z_ARRVAL_P(sd)->nNumOfElements == 3) {
            zval *sv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sd), sv) {
                norm.stdDev.push_back(static_cast<float>(zval_get_double(sv)));
            }
            ZEND_HASH_FOREACH_END();
        }
    }

    ortv::EmbeddingOptions eopts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *pool = zend_hash_str_find(Z_ARRVAL_P(options_z), "pooling",
                                        sizeof("pooling") - 1);
        if (pool != nullptr && Z_TYPE_P(pool) == IS_STRING) {
            std::string mode(Z_STRVAL_P(pool));
            if (mode == "none") eopts.pooling = ortv::EmbeddingPooling::None;
            else if (mode == "mean") eopts.pooling = ortv::EmbeddingPooling::Mean;
            else if (mode == "cls") eopts.pooling = ortv::EmbeddingPooling::Cls;
            else {
                throwDecodeError("pooling must be none, mean or cls");
                RETURN_THROWS();
            }
        }
        zval *normFlag = zend_hash_str_find(Z_ARRVAL_P(options_z), "normalize",
                                            sizeof("normalize") - 1);
        if (normFlag != nullptr) eopts.normalize = zend_is_true(normFlag);
        std::string dimErr;
        if (!optBoundedInt32(options_z, "dimensions", eopts.dimensions, 0,
                              kEmbedDimMax, eopts.dimensions, dimErr)) {
            throwDecodeError(dimErr);
            RETURN_THROWS();
        }
        zval *layout = zend_hash_str_find(Z_ARRVAL_P(options_z), "layout",
                                          sizeof("layout") - 1);
        if (layout != nullptr && Z_TYPE_P(layout) == IS_STRING) {
            const char *order = Z_STRVAL_P(layout);
            if (std::strcmp(order, "nchw") == 0) eopts.nchw = true;
            else if (std::strcmp(order, "nhwc") == 0) eopts.nchw = false;
            else {
                throwDecodeError("layout must be nchw or nhwc");
                RETURN_THROWS();
            }
        }
    }

    try {
        ortv::ImageBuffer resized = ortv::resizeRgb(*self->buffer, modelW, modelH);
        ortv::WarpTensor tensor = ortv::flattenRgb(resized, norm);

        std::vector<float> head;
        std::vector<int64_t> shape;
        std::string err;
        if (!runSessionHead(session_z, tensor.data, tensor.height, tensor.width,
                            head, shape, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }
        std::vector<float> vec = ortv::reduceEmbedding(head.data(), shape, eopts);

        array_init(return_value);
        add_assoc_long(return_value, "dimensions", static_cast<zend_long>(vec.size()));
        zval data;
        array_init(&data);
        for (float v : vec) add_next_index_double(&data, v);
        add_assoc_zval(return_value, "data", &data);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Embedder, embedImages) {
    zval *session_z = nullptr;
    zval *images_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_ARRAY(images_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    array_init(return_value);
    if (Z_ARRVAL_P(images_z)->nNumOfElements == 0) {
        return;
    }

    std::string optErr;
    int32_t modelW, modelH;
    if (!optBoundedInt32(options_z, "width", 224, 1, 4096, modelW, optErr) ||
        !optBoundedInt32(options_z, "height", 224, 1, 4096, modelH, optErr)) {
        throwDecodeError(optErr);
        RETURN_THROWS();
    }
    int32_t maxBatch;
    if (!optBoundedInt32(options_z, "maxBatchSize", 8, kCountMin, kCountMax,
                          maxBatch, optErr)) {
        throwDecodeError(optErr);
        RETURN_THROWS();
    }

    ortv::WarpNormalize norm;
    norm.scale = static_cast<float>(optDouble(options_z, "scale", 1.0 / 255.0));
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *mean = zend_hash_str_find(Z_ARRVAL_P(options_z), "mean",
                                        sizeof("mean") - 1);
        if (mean != nullptr && Z_TYPE_P(mean) == IS_ARRAY &&
            Z_ARRVAL_P(mean)->nNumOfElements == 3) {
            zval *mv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(mean), mv) {
                norm.mean.push_back(static_cast<float>(zval_get_double(mv)));
            }
            ZEND_HASH_FOREACH_END();
        }
        zval *sd = zend_hash_str_find(Z_ARRVAL_P(options_z), "std",
                                      sizeof("std") - 1);
        if (sd != nullptr && Z_TYPE_P(sd) == IS_ARRAY &&
            Z_ARRVAL_P(sd)->nNumOfElements == 3) {
            zval *sv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sd), sv) {
                norm.stdDev.push_back(static_cast<float>(zval_get_double(sv)));
            }
            ZEND_HASH_FOREACH_END();
        }
    }

    ortv::EmbeddingOptions eopts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *pool = zend_hash_str_find(Z_ARRVAL_P(options_z), "pooling",
                                        sizeof("pooling") - 1);
        if (pool != nullptr && Z_TYPE_P(pool) == IS_STRING) {
            std::string mode(Z_STRVAL_P(pool));
            if (mode == "none") eopts.pooling = ortv::EmbeddingPooling::None;
            else if (mode == "mean") eopts.pooling = ortv::EmbeddingPooling::Mean;
            else if (mode == "cls") eopts.pooling = ortv::EmbeddingPooling::Cls;
            else {
                throwDecodeError("pooling must be none, mean or cls");
                RETURN_THROWS();
            }
        }
        zval *normFlag = zend_hash_str_find(Z_ARRVAL_P(options_z), "normalize",
                                            sizeof("normalize") - 1);
        if (normFlag != nullptr) eopts.normalize = zend_is_true(normFlag);
        std::string dimErr;
        if (!optBoundedInt32(options_z, "dimensions", eopts.dimensions, 0,
                              kEmbedDimMax, eopts.dimensions, dimErr)) {
            throwDecodeError(dimErr);
            RETURN_THROWS();
        }
        zval *layout = zend_hash_str_find(Z_ARRVAL_P(options_z), "layout",
                                          sizeof("layout") - 1);
        if (layout != nullptr && Z_TYPE_P(layout) == IS_STRING) {
            const char *order = Z_STRVAL_P(layout);
            if (std::strcmp(order, "nchw") == 0) eopts.nchw = true;
            else if (std::strcmp(order, "nhwc") == 0) eopts.nchw = false;
            else {
                throwDecodeError("layout must be nchw or nhwc");
                RETURN_THROWS();
            }
        }
    }

    const size_t total = Z_ARRVAL_P(images_z)->nNumOfElements;
    const size_t sampleFloats =
        ortv::sizeProduct(ortv::sizeProduct(static_cast<size_t>(modelW),
                                            static_cast<size_t>(modelH),
                                            "embedding sample"),
                          3, "embedding sample");

    std::vector<zval *> imagePtrs;
    try {
        imagePtrs.reserve(total);
        zval *imageZ;
        ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(images_z), imageZ) {
            imagePtrs.push_back(imageZ);
        }
        ZEND_HASH_FOREACH_END();
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }

    size_t offset = 0;
    try {
        while (offset < total) {
            const int32_t count = static_cast<int32_t>(
                std::min<int64_t>(maxBatch, static_cast<int64_t>(total - offset)));

            std::vector<float> batch;
            batch.reserve(ortv::sizeProduct(static_cast<size_t>(count),
                                           sampleFloats, "embedding batch"));
            for (int32_t i = 0; i < count; ++i) {
                zval *imageZ = imagePtrs[offset + i];
                if (Z_TYPE_P(imageZ) != IS_OBJECT ||
                    Z_OBJCE_P(imageZ) != image_ce) {
                    throwDecodeError("embedImages expects an array of Image objects");
                    RETURN_THROWS();
                }
                auto *self = imageObjectFromZendObject(Z_OBJ_P(imageZ));
                if (self->buffer == nullptr) {
                    throwDecodeError("image is not decoded");
                    RETURN_THROWS();
                }
                ortv::ImageBuffer resized =
                    ortv::resizeRgb(*self->buffer, modelW, modelH);
                ortv::WarpTensor tensor = ortv::flattenRgb(resized, norm);
                if (tensor.data.size() != sampleFloats) {
                    throwDecodeError("preprocessed sample size disagrees with model input");
                    RETURN_THROWS();
                }
                batch.insert(batch.end(), tensor.data.begin(), tensor.data.end());
            }

            std::vector<float> head;
            std::vector<int64_t> shape;
            std::string err;
            if (!runSessionBatchHead(session_z, batch, count, modelH, modelW,
                                     head, shape, err)) {
                throwDecodeError(err);
                RETURN_THROWS();
            }

            const int64_t outBatch = shape.size() == 1 ? 1 : shape[0];
            if (outBatch != count) {
                throwDecodeError("embedding output batch does not match inputs");
                RETURN_THROWS();
            }
            std::vector<int64_t> sampleShape(
                shape.begin() + (shape.size() == 1 ? 0 : 1), shape.end());
            size_t sampleTotal = 1;
            for (int64_t dim : sampleShape) {
                if (dim <= 0) {
                    throwDecodeError("embedding output shape axis is empty");
                    RETURN_THROWS();
                }
                if (sampleTotal > std::numeric_limits<size_t>::max() /
                                    static_cast<size_t>(dim)) {
                    throwDecodeError("embedding output overflows");
                    RETURN_THROWS();
                }
                sampleTotal *= static_cast<size_t>(dim);
            }
            const size_t expected =
                ortv::sizeProduct(static_cast<size_t>(count), sampleTotal,
                                  "embedding output");
            if (head.size() != expected) {
                throwDecodeError("embedding output size disagrees with shape");
                RETURN_THROWS();
            }

            for (int32_t i = 0; i < count; ++i) {
                std::vector<float> vec = ortv::reduceEmbedding(
                    head.data() + static_cast<size_t>(i) * sampleTotal,
                    shape, eopts);
                zval row;
                array_init(&row);
                add_assoc_long(&row, "dimensions", static_cast<zend_long>(vec.size()));
                zval data;
                array_init(&data);
                for (float v : vec) add_next_index_double(&data, v);
                add_assoc_zval(&row, "data", &data);
                add_next_index_zval(return_value, &row);
            }
            offset += static_cast<size_t>(count);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

static void appendQuad(zval &row, const std::array<ortv::QuadPoint, 4> &quad) {
    zval q;
    array_init(&q);
    for (int32_t i = 0; i < 4; ++i) {
        zval pt;
        array_init(&pt);
        add_assoc_double(&pt, "x", quad[i].x);
        add_assoc_double(&pt, "y", quad[i].y);
        add_next_index_zval(&q, &pt);
    }
    add_assoc_zval(&row, "quad", &q);
}

static void appendDocumentRow(zval &returnValue, const ortv::DocumentResult &r) {
    zval row;
    array_init(&row);
    add_assoc_double(&row, "x1", r.x1);
    add_assoc_double(&row, "y1", r.y1);
    add_assoc_double(&row, "x2", r.x2);
    add_assoc_double(&row, "y2", r.y2);
    add_assoc_double(&row, "score", r.score);
    appendQuad(row, r.quad);
    add_next_index_zval(&returnValue, &row);
}

PHP_METHOD(OnnxRuntime_Vision_Document, detectQuad) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    size_t floats = 0;
    if (!floatBufferOk(shape, ZSTR_LEN(bytes), floats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::DocumentQuadOptions qopts;
    qopts.normalized = optLong(options_z, "normalized", 1) != 0;
    if (!optFiniteScore(options_z, "score", qopts.score, qopts.score,
                        "score", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    std::string docErr;
    int32_t modelW, modelH;
    if (!optBoundedInt32(options_z, "modelW", 128, kModelDimMin, kModelDimMax,
                          modelW, docErr) ||
        !optBoundedInt32(options_z, "modelH", 128, kModelDimMin, kModelDimMax,
                          modelH, docErr)) {
        throwDecodeError(docErr);
        RETURN_THROWS();
    }

    try {
        ortv::LetterboxGeo geo = geoFromOptions(options_z, modelW, modelH);
        std::vector<float> head(floats);
        std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        std::optional<ortv::DocumentResult> r =
            ortv::detectDocumentQuad(head.data(), shape, geo, qopts);
        array_init(return_value);
        if (r.has_value()) appendDocumentRow(*return_value, *r);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Document, detectMask) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (shape.size() < 2 || shape.size() > 4) {
        throwDecodeError("document mask shape must be [H,W], [1,H,W], "
                         "[1,1,H,W] or [1,C,H,W]");
        RETURN_THROWS();
    }
    const int32_t height = static_cast<int32_t>(shape[shape.size() - 2]);
    const int32_t width = static_cast<int32_t>(shape[shape.size() - 1]);
    size_t floats = 0;
    if (!floatBufferOk(shape, ZSTR_LEN(bytes), floats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::DocumentMaskOptions mopts;
    if (!optFiniteScore(options_z, "threshold", mopts.threshold,
                        mopts.threshold, "threshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (!optBoundedInt32(options_z, "minSize", mopts.minSize, kCountMin,
                          kPixelMax, mopts.minSize, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *act = zend_hash_str_find(Z_ARRVAL_P(options_z), "activation",
                                        sizeof("activation") - 1);
        if (act != nullptr && Z_TYPE_P(act) == IS_STRING) {
            const std::string v = ZSTR_VAL(Z_STR_P(act));
            if (v == "sigmoid") mopts.activation = ortv::DocMaskActivation::Sigmoid;
            else if (v == "none") mopts.activation = ortv::DocMaskActivation::None;
            else mopts.activation = ortv::DocMaskActivation::Auto;
        }
        zval *region = zend_hash_str_find(Z_ARRVAL_P(options_z), "region",
                                          sizeof("region") - 1);
        if (region != nullptr && Z_TYPE_P(region) == IS_STRING &&
            std::string(ZSTR_VAL(Z_STR_P(region))) == "largest") {
            mopts.region = ortv::DocMaskRegion::Largest;
        }
    }

    try {
        ortv::LetterboxGeo geo =
            geoFromOptions(options_z, width, height);
        std::vector<float> map(floats);
        std::memcpy(map.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        std::optional<ortv::DocumentResult> r =
            ortv::detectDocumentMask(map.data(), shape, geo, mopts);
        array_init(return_value);
        if (r.has_value()) appendDocumentRow(*return_value, *r);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Document, detectQuadSession) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::string qErr;
    int32_t modelW, modelH, pad;
    if (!optBoundedInt32(options_z, "modelW", 128, kModelDimMin, kModelDimMax,
                          modelW, qErr) ||
        !optBoundedInt32(options_z, "modelH", 128, kModelDimMin, kModelDimMax,
                          modelH, qErr) ||
        !optBoundedInt32(options_z, "pad", 114, kPadMin, kPadMax, pad, qErr)) {
        throwDecodeError(qErr);
        RETURN_THROWS();
    }

    ortv::DocumentQuadOptions qopts;
    std::string error;
    qopts.normalized = optLong(options_z, "normalized", 1) != 0;
    if (!optFiniteScore(options_z, "score", qopts.score, qopts.score,
                        "score", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::ModelInput input =
            ortv::letterboxRgb(*self->buffer, modelW, modelH, pad);
        std::vector<float> head;
        std::vector<int64_t> shape;
        std::string err;
        if (!runSessionHead(session_z, input.data, input.height, input.width,
                            head, shape, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }

        std::optional<ortv::DocumentResult> r =
            ortv::detectDocumentQuad(head.data(), shape, input.geo, qopts);
        array_init(return_value);
        if (r.has_value()) appendDocumentRow(*return_value, *r);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Document, detectMaskSession) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::string qErr;
    int32_t modelW, modelH, pad;
    if (!optBoundedInt32(options_z, "modelW", 128, kModelDimMin, kModelDimMax,
                          modelW, qErr) ||
        !optBoundedInt32(options_z, "modelH", 128, kModelDimMin, kModelDimMax,
                          modelH, qErr) ||
        !optBoundedInt32(options_z, "pad", 114, kPadMin, kPadMax, pad, qErr)) {
        throwDecodeError(qErr);
        RETURN_THROWS();
    }

    ortv::DocumentMaskOptions mopts;
    std::string error;
    if (!optFiniteScore(options_z, "threshold", mopts.threshold,
                        mopts.threshold, "threshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (!optBoundedInt32(options_z, "minSize", mopts.minSize, kCountMin,
                          kPixelMax, mopts.minSize, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::WarpNormalize norm;
    norm.scale = static_cast<float>(optDouble(options_z, "scale", 1.0 / 255.0));
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *act = zend_hash_str_find(Z_ARRVAL_P(options_z), "activation",
                                        sizeof("activation") - 1);
        if (act != nullptr && Z_TYPE_P(act) == IS_STRING) {
            const std::string v = ZSTR_VAL(Z_STR_P(act));
            if (v == "sigmoid") mopts.activation = ortv::DocMaskActivation::Sigmoid;
            else if (v == "none") mopts.activation = ortv::DocMaskActivation::None;
            else mopts.activation = ortv::DocMaskActivation::Auto;
        }
        zval *region = zend_hash_str_find(Z_ARRVAL_P(options_z), "region",
                                          sizeof("region") - 1);
        if (region != nullptr && Z_TYPE_P(region) == IS_STRING &&
            std::string(ZSTR_VAL(Z_STR_P(region))) == "largest") {
            mopts.region = ortv::DocMaskRegion::Largest;
        }
        zval *mean = zend_hash_str_find(Z_ARRVAL_P(options_z), "mean",
                                        sizeof("mean") - 1);
        if (mean != nullptr && Z_TYPE_P(mean) == IS_ARRAY &&
            Z_ARRVAL_P(mean)->nNumOfElements == 3) {
            zval *mv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(mean), mv) {
                norm.mean.push_back(static_cast<float>(zval_get_double(mv)));
            }
            ZEND_HASH_FOREACH_END();
        }
        zval *sd = zend_hash_str_find(Z_ARRVAL_P(options_z), "std",
                                      sizeof("std") - 1);
        if (sd != nullptr && Z_TYPE_P(sd) == IS_ARRAY &&
            Z_ARRVAL_P(sd)->nNumOfElements == 3) {
            zval *sv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sd), sv) {
                norm.stdDev.push_back(static_cast<float>(zval_get_double(sv)));
            }
            ZEND_HASH_FOREACH_END();
        }
    }

    try {
        std::vector<float> head;
        std::vector<int64_t> shape;
        std::string err;
        ortv::LetterboxGeo geo;

        ortv::LetterboxCanvas canvas =
            ortv::letterboxBuffer(*self->buffer, modelW, modelH, pad);
        ortv::WarpTensor tensor = ortv::flattenRgb(canvas.buffer, norm);
        geo = canvas.geo;
        if (!runSessionHead(session_z, tensor.data, tensor.height, tensor.width,
                            head, shape, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }

        std::optional<ortv::DocumentResult> r =
            ortv::detectDocumentMask(head.data(), shape, geo, mopts);
        array_init(return_value);
        if (r.has_value()) appendDocumentRow(*return_value, *r);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

void appendFaceDetectionRows(zval *returnValue,
                             const std::vector<ortv::FaceDetection> &faces) {
    array_init(returnValue);
    for (const ortv::FaceDetection &f : faces) {
        zval row;
        array_init(&row);
        add_assoc_double(&row, "x1", f.x1);
        add_assoc_double(&row, "y1", f.y1);
        add_assoc_double(&row, "x2", f.x2);
        add_assoc_double(&row, "y2", f.y2);
        add_assoc_double(&row, "score", f.score);
        zval kps;
        array_init(&kps);
        for (const ortv::FaceKeypoint &k : f.keypoints) {
            zval pt;
            array_init(&pt);
            add_assoc_double(&pt, "x", k.point.x);
            add_assoc_double(&pt, "y", k.point.y);
            add_assoc_double(&pt, "score", k.score);
            add_assoc_stringl(&pt, "name", k.name.c_str(), k.name.size());
            add_next_index_zval(&kps, &pt);
        }
        add_assoc_zval(&row, "keypoints", &kps);
        add_next_index_zval(returnValue, &row);
    }
}

PHP_METHOD(OnnxRuntime_Vision_Face, detect) {
    zend_string *regBytes = nullptr;
    zval *regShape_z = nullptr;
    zend_string *clsBytes = nullptr;
    zval *clsShape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(4, 5)
        Z_PARAM_STR(regBytes)
        Z_PARAM_ARRAY(regShape_z)
        Z_PARAM_STR(clsBytes)
        Z_PARAM_ARRAY(clsShape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> regShape, clsShape;
    std::string error;
    if (!parseShape(regShape_z, regShape, error) ||
        !parseShape(clsShape_z, clsShape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    size_t regFloats = 0, clsFloats = 0;
    if (!floatBufferOk(regShape, ZSTR_LEN(regBytes), regFloats, error) ||
        !floatBufferOk(clsShape, ZSTR_LEN(clsBytes), clsFloats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::BlazeFaceOptions bopts;
    if (!optFiniteScore(options_z, "scoreThreshold", bopts.scoreThreshold,
                        bopts.scoreThreshold, "scoreThreshold", error) ||
        !optFiniteScore(options_z, "iouThreshold", bopts.iouThreshold,
                        bopts.iouThreshold, "iouThreshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (!optBoundedInt32(options_z, "maxDetections", bopts.maxDetections,
                          kCountMin, kCountMax, bopts.maxDetections, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::LetterboxGeo geo = geoFromOptions(options_z, 128, 128);
        std::vector<float> reg(regFloats), cls(clsFloats);
        std::memcpy(reg.data(), ZSTR_VAL(regBytes), regFloats * sizeof(float));
        std::memcpy(cls.data(), ZSTR_VAL(clsBytes), clsFloats * sizeof(float));
        std::vector<ortv::FaceDetection> faces =
            ortv::detectBlazeFace(reg.data(), regShape, cls.data(), clsShape,
                                  geo, bopts);
        appendFaceDetectionRows(return_value, faces);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Face, detectFaces) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::string qErr;
    int32_t modelW, modelH, pad;
    if (!optBoundedInt32(options_z, "modelW", 128, kModelDimMin, kModelDimMax,
                          modelW, qErr) ||
        !optBoundedInt32(options_z, "modelH", 128, kModelDimMin, kModelDimMax,
                          modelH, qErr) ||
        !optBoundedInt32(options_z, "pad", 114, kPadMin, kPadMax, pad, qErr)) {
        throwDecodeError(qErr);
        RETURN_THROWS();
    }

    ortv::BlazeFaceOptions bopts;
    std::string error;
    if (!optFiniteScore(options_z, "scoreThreshold", bopts.scoreThreshold,
                        bopts.scoreThreshold, "scoreThreshold", error) ||
        !optFiniteScore(options_z, "iouThreshold", bopts.iouThreshold,
                        bopts.iouThreshold, "iouThreshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (!optBoundedInt32(options_z, "maxDetections", bopts.maxDetections,
                          kCountMin, kCountMax, bopts.maxDetections, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::ModelInput input =
            ortv::letterboxRgb(*self->buffer, modelW, modelH, pad);

        BridgeOptions boptsAbi;
        boptsAbi.dtype = PHP_ORT_TENSOR_FLOAT;
        boptsAbi.layout = PHP_ORT_LAYOUT_NONE;
        boptsAbi.channels = 3;
        php_ort_tensor_options_v1 abi;
        fillAbiOptions(boptsAbi, abi);

        std::vector<int64_t> shape = {1, 3, input.height, input.width};
        ortv::CoreChainResult chain = ortv::runOnBuffer(
            session_z, input.data.data(), input.data.size() * sizeof(float),
            shape.data(), shape.size(), &abi);
        if (!chain.runOk || chain.outputs.empty() || !chain.bytesOk) {
            throwDecodeError(chain.error.empty() ? "inference failed" : chain.error);
            RETURN_THROWS();
        }

        const ortv::CoreOutput *regOut = nullptr;
        const ortv::CoreOutput *clsOut = nullptr;
        for (const ortv::CoreOutput &out : chain.outputs) {
            if (!out.valid || out.dtype != PHP_ORT_TENSOR_FLOAT ||
                out.shape.size() != 3 || out.shape[0] != 1) {
                continue;
            }
            if (out.shape[2] == 16) regOut = &out;
            else if (out.shape[2] == 1) clsOut = &out;
        }
        if (regOut == nullptr || clsOut == nullptr) {
            if (chain.outputs.size() >= 2 && chain.outputs[0].valid &&
                chain.outputs[1].valid) {
                regOut = &chain.outputs[0];
                clsOut = &chain.outputs[1];
            } else {
                throwDecodeError("blazeface: expected regressor [1,896,16] and "
                                 "classifier [1,896,1] outputs");
                RETURN_THROWS();
            }
        }

        std::string headErr;
        size_t regFloats = 0, clsFloats = 0;
        if (!floatBufferOk(regOut->shape, regOut->bytes.size(), regFloats, headErr) ||
            !floatBufferOk(clsOut->shape, clsOut->bytes.size(), clsFloats, headErr)) {
            throwDecodeError(headErr);
            RETURN_THROWS();
        }

        std::vector<float> reg(regFloats), cls(clsFloats);
        std::memcpy(reg.data(), regOut->bytes.data(), regFloats * sizeof(float));
        std::memcpy(cls.data(), clsOut->bytes.data(), clsFloats * sizeof(float));

        std::vector<ortv::FaceDetection> faces = ortv::detectBlazeFace(
            reg.data(), regOut->shape, cls.data(), clsOut->shape, input.geo, bopts);
        appendFaceDetectionRows(return_value, faces);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Face, recognize) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *faces_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(3, 4)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_ARRAY(faces_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::string optErr;
    int32_t modelW, modelH;
    if (!optBoundedInt32(options_z, "width", 112, 1, 4096, modelW, optErr) ||
        !optBoundedInt32(options_z, "height", 112, 1, 4096, modelH, optErr)) {
        throwDecodeError(optErr);
        RETURN_THROWS();
    }

    ortv::WarpNormalize norm;
    norm.scale = static_cast<float>(optDouble(options_z, "scale", 1.0 / 255.0));
    norm.mean = {0.5f, 0.5f, 0.5f};
    norm.stdDev = {0.5f, 0.5f, 0.5f};
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *mean = zend_hash_str_find(Z_ARRVAL_P(options_z), "mean",
                                        sizeof("mean") - 1);
        if (mean != nullptr && Z_TYPE_P(mean) == IS_ARRAY &&
            Z_ARRVAL_P(mean)->nNumOfElements == 3) {
            norm.mean.clear();
            zval *mv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(mean), mv) {
                norm.mean.push_back(static_cast<float>(zval_get_double(mv)));
            }
            ZEND_HASH_FOREACH_END();
        }
        zval *sd = zend_hash_str_find(Z_ARRVAL_P(options_z), "std",
                                      sizeof("std") - 1);
        if (sd != nullptr && Z_TYPE_P(sd) == IS_ARRAY &&
            Z_ARRVAL_P(sd)->nNumOfElements == 3) {
            norm.stdDev.clear();
            zval *sv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sd), sv) {
                norm.stdDev.push_back(static_cast<float>(zval_get_double(sv)));
            }
            ZEND_HASH_FOREACH_END();
        }
    }

    ortv::EmbeddingOptions eopts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *pool = zend_hash_str_find(Z_ARRVAL_P(options_z), "pooling",
                                        sizeof("pooling") - 1);
        if (pool != nullptr && Z_TYPE_P(pool) == IS_STRING) {
            std::string mode(Z_STRVAL_P(pool));
            if (mode == "none") eopts.pooling = ortv::EmbeddingPooling::None;
            else if (mode == "mean") eopts.pooling = ortv::EmbeddingPooling::Mean;
            else if (mode == "cls") eopts.pooling = ortv::EmbeddingPooling::Cls;
            else {
                throwDecodeError("pooling must be none, mean or cls");
                RETURN_THROWS();
            }
        }
        zval *normFlag = zend_hash_str_find(Z_ARRVAL_P(options_z), "normalize",
                                            sizeof("normalize") - 1);
        if (normFlag != nullptr) eopts.normalize = zend_is_true(normFlag);
        std::string dimErr;
        if (!optBoundedInt32(options_z, "dimensions", eopts.dimensions, 0,
                              kEmbedDimMax, eopts.dimensions, dimErr)) {
            throwDecodeError(dimErr);
            RETURN_THROWS();
        }
        zval *layout = zend_hash_str_find(Z_ARRVAL_P(options_z), "layout",
                                          sizeof("layout") - 1);
        if (layout != nullptr && Z_TYPE_P(layout) == IS_STRING) {
            const char *order = Z_STRVAL_P(layout);
            if (std::strcmp(order, "nchw") == 0) eopts.nchw = true;
            else if (std::strcmp(order, "nhwc") == 0) eopts.nchw = false;
            else {
                throwDecodeError("layout must be nchw or nhwc");
                RETURN_THROWS();
            }
        }
    }

    std::string err;
    array_init(return_value);
    zval *faceZ;
    ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(faces_z), faceZ) {
        ortv::FaceLandmarks landmarks;
        float bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
        bool hasBox = false;
        double score = 0.0;
        bool hasScore = false;
        if (!parseFaceRegion(faceZ, landmarks, bx0, by0, bx1, by1, hasBox,
                             score, hasScore, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }

        try {
            ortv::ImageBuffer aligned =
                ortv::alignFace(*self->buffer, landmarks, modelW, modelH);
            ortv::WarpTensor tensor = ortv::flattenRgb(aligned, norm);

            std::vector<float> head;
            std::vector<int64_t> shape;
            if (!runSessionHead(session_z, tensor.data, tensor.height, tensor.width,
                                head, shape, err)) {
                throwDecodeError(err);
                RETURN_THROWS();
            }
            std::vector<float> vec = ortv::reduceEmbedding(head.data(), shape, eopts);

            zval row;
            array_init(&row);
            add_assoc_long(&row, "dimensions", static_cast<zend_long>(vec.size()));
            zval data;
            array_init(&data);
            for (float v : vec) add_next_index_double(&data, v);
            add_assoc_zval(&row, "data", &data);
            if (hasScore) add_assoc_double(&row, "score", score);
            if (hasBox) {
                zval box;
                array_init(&box);
                add_assoc_double(&box, "x0", bx0);
                add_assoc_double(&box, "y0", by0);
                add_assoc_double(&box, "x1", bx1);
                add_assoc_double(&box, "y1", by1);
                add_assoc_zval(&row, "box", &box);
            }
            add_next_index_zval(return_value, &row);
        } catch (...) {
            convertCppException();
            RETURN_THROWS();
        }
    }
    ZEND_HASH_FOREACH_END();
}

PHP_METHOD(OnnxRuntime_Vision_Pose, detect) {
    zend_string *bytes = nullptr;
    zval *shape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_STR(bytes)
        Z_PARAM_ARRAY(shape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> shape;
    std::string error;
    if (!parseShape(shape_z, shape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    size_t floats = 0;
    if (!floatBufferOk(shape, ZSTR_LEN(bytes), floats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::MoveNetOptions popts;
    popts.normalized = optLong(options_z, "normalized", 1) != 0;
    if (!optFiniteScore(options_z, "keypointThreshold", popts.keypointThreshold,
                        popts.keypointThreshold, "keypointThreshold", error) ||
        !optFiniteScore(options_z, "personThreshold", popts.personThreshold,
                        popts.personThreshold, "personThreshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    int32_t modelW, modelH;
    if (!optBoundedInt32(options_z, "modelW", 192, kModelDimMin, kModelDimMax,
                          modelW, error) ||
        !optBoundedInt32(options_z, "modelH", 192, kModelDimMin, kModelDimMax,
                          modelH, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::LetterboxGeo geo = geoFromOptions(options_z, modelW, modelH);
        std::vector<float> head(floats);
        std::memcpy(head.data(), ZSTR_VAL(bytes), floats * sizeof(float));
        std::vector<ortv::PoseDetection> people =
            ortv::detectMoveNet(head.data(), shape, geo, popts);
        array_init(return_value);
        for (const ortv::PoseDetection &p : people) {
            zval row;
            array_init(&row);
            add_assoc_double(&row, "x1", p.x1);
            add_assoc_double(&row, "y1", p.y1);
            add_assoc_double(&row, "x2", p.x2);
            add_assoc_double(&row, "y2", p.y2);
            add_assoc_double(&row, "score", p.score);
            zval kps;
            array_init(&kps);
            for (const ortv::PoseKeypoint &k : p.keypoints) {
                zval pt;
                array_init(&pt);
                add_assoc_double(&pt, "x", k.point.x);
                add_assoc_double(&pt, "y", k.point.y);
                add_assoc_double(&pt, "score", k.score);
                add_assoc_stringl(&pt, "name", k.name.c_str(), k.name.size());
                add_next_index_zval(&kps, &pt);
            }
            add_assoc_zval(&row, "keypoints", &kps);
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Pose, detectSession) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    ortv::MoveNetOptions popts;
    std::string error;
    popts.normalized = optLong(options_z, "normalized", 1) != 0;
    if (!optFiniteScore(options_z, "keypointThreshold", popts.keypointThreshold,
                        popts.keypointThreshold, "keypointThreshold", error) ||
        !optFiniteScore(options_z, "personThreshold", popts.personThreshold,
                        popts.personThreshold, "personThreshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    int32_t modelW, modelH, pad;
    if (!optBoundedInt32(options_z, "modelW", 192, kModelDimMin, kModelDimMax,
                          modelW, error) ||
        !optBoundedInt32(options_z, "modelH", 192, kModelDimMin, kModelDimMax,
                          modelH, error) ||
        !optBoundedInt32(options_z, "pad", 114, kPadMin, kPadMax, pad, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::CoreInputInfo inputInfo = ortv::sessionInputInfo(session_z, 0);

        std::vector<float> head;
        std::vector<int64_t> shape;
        std::string err;
        ortv::LetterboxGeo geo;

        const bool int32Hwc = inputInfo.valid &&
            inputInfo.dtype == PHP_ORT_TENSOR_INT32 &&
            inputInfo.shape.size() == 4 && inputInfo.shape[0] == 1;

        if (int32Hwc) {
            ortv::LetterboxCanvas canvas =
                ortv::letterboxBuffer(*self->buffer, modelW, modelH, pad);
            geo = canvas.geo;

            const size_t pixels = ortv::sizeProduct(
                ortv::sizeProduct(static_cast<size_t>(modelW),
                                   static_cast<size_t>(modelH), "pose input"),
                3, "pose input");
            std::vector<int32_t> pixelsI32(pixels);
            for (size_t i = 0; i < pixels; ++i) {
                pixelsI32[i] = static_cast<int32_t>(canvas.buffer.data[i]);
            }

            BridgeOptions bopts;
            bopts.dtype = PHP_ORT_TENSOR_INT32;
            bopts.layout = PHP_ORT_LAYOUT_NONE;
            bopts.channels = 3;
            std::vector<int64_t> inputShape = {1, modelH, modelW, 3};
            if (!runSessionRaw(session_z, pixelsI32.data(),
                               pixelsI32.size() * sizeof(int32_t),
                               inputShape, bopts, head, shape, err)) {
                throwDecodeError(err);
                RETURN_THROWS();
            }
        } else {
            ortv::ModelInput input =
                ortv::letterboxRgb(*self->buffer, modelW, modelH, pad);
            geo = input.geo;
            if (!runSessionHead(session_z, input.data, input.height, input.width,
                                head, shape, err)) {
                throwDecodeError(err);
                RETURN_THROWS();
            }
        }

        std::vector<ortv::PoseDetection> people =
            ortv::detectMoveNet(head.data(), shape, geo, popts);
        array_init(return_value);
        for (const ortv::PoseDetection &p : people) {
            zval row;
            array_init(&row);
            add_assoc_double(&row, "x1", p.x1);
            add_assoc_double(&row, "y1", p.y1);
            add_assoc_double(&row, "x2", p.x2);
            add_assoc_double(&row, "y2", p.y2);
            add_assoc_double(&row, "score", p.score);
            zval kps;
            array_init(&kps);
            for (const ortv::PoseKeypoint &k : p.keypoints) {
                zval pt;
                array_init(&pt);
                add_assoc_double(&pt, "x", k.point.x);
                add_assoc_double(&pt, "y", k.point.y);
                add_assoc_double(&pt, "score", k.score);
                add_assoc_stringl(&pt, "name", k.name.c_str(), k.name.size());
                add_next_index_zval(&kps, &pt);
            }
            add_assoc_zval(&row, "keypoints", &kps);
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Segmenter, segment) {
    zend_string *predBytes = nullptr;
    zval *predShape_z = nullptr;
    zend_string *protoBytes = nullptr;
    zval *protoShape_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(4, 5)
        Z_PARAM_STR(predBytes)
        Z_PARAM_ARRAY(predShape_z)
        Z_PARAM_STR(protoBytes)
        Z_PARAM_ARRAY(protoShape_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    std::vector<int64_t> predShape, protoShape;
    std::string error;
    if (!parseShape(predShape_z, predShape, error) ||
        !parseShape(protoShape_z, protoShape, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    size_t predFloats = 0, protoFloats = 0;
    if (!floatBufferOk(predShape, ZSTR_LEN(predBytes), predFloats, error) ||
        !floatBufferOk(protoShape, ZSTR_LEN(protoBytes), protoFloats, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    ortv::SegmentationOptions sopts;
    if (!optFiniteScore(options_z, "scoreThreshold", sopts.scoreThreshold,
                        sopts.scoreThreshold, "scoreThreshold", error) ||
        !optFiniteScore(options_z, "iouThreshold", sopts.iouThreshold,
                        sopts.iouThreshold, "iouThreshold", error) ||
        !optFiniteScore(options_z, "maskThreshold", sopts.maskThreshold,
                        sopts.maskThreshold, "maskThreshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (!optBoundedInt32(options_z, "maxDetections", sopts.maxDetections,
                          kCountMin, kCountMax, sopts.maxDetections, error) ||
        !optBoundedInt32(options_z, "maxMaskExtent", sopts.maxMaskExtent, 1,
                          4096, sopts.maxMaskExtent, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    int32_t modelW, modelH;
    if (!optBoundedInt32(options_z, "modelW", 640, kModelDimMin, kModelDimMax,
                          modelW, error) ||
        !optBoundedInt32(options_z, "modelH", 640, kModelDimMin, kModelDimMax,
                          modelH, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::LetterboxGeo geo = geoFromOptions(options_z, modelW, modelH);
        std::vector<float> pred(predFloats), proto(protoFloats);
        std::memcpy(pred.data(), ZSTR_VAL(predBytes), predFloats * sizeof(float));
        std::memcpy(proto.data(), ZSTR_VAL(protoBytes), protoFloats * sizeof(float));
        std::vector<ortv::Segmentation> segs =
            ortv::segmentYolo(pred.data(), predShape, proto.data(), protoShape,
                              geo, sopts);
        array_init(return_value);
        for (const ortv::Segmentation &s : segs) {
            zval row;
            array_init(&row);
            add_assoc_long(&row, "classId", s.classId);
            add_assoc_double(&row, "score", s.score);
            add_assoc_double(&row, "x1", s.x1);
            add_assoc_double(&row, "y1", s.y1);
            add_assoc_double(&row, "x2", s.x2);
            add_assoc_double(&row, "y2", s.y2);
            add_assoc_long(&row, "width", s.width);
            add_assoc_long(&row, "height", s.height);
            add_assoc_stringl(&row, "mask",
                              reinterpret_cast<const char *>(s.mask.data()),
                              s.mask.size());
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Segmenter, segmentSession) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    ortv::SegmentationOptions sopts;
    std::string error;
    if (!optFiniteScore(options_z, "scoreThreshold", sopts.scoreThreshold,
                        sopts.scoreThreshold, "scoreThreshold", error) ||
        !optFiniteScore(options_z, "iouThreshold", sopts.iouThreshold,
                        sopts.iouThreshold, "iouThreshold", error) ||
        !optFiniteScore(options_z, "maskThreshold", sopts.maskThreshold,
                        sopts.maskThreshold, "maskThreshold", error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    if (!optBoundedInt32(options_z, "maxDetections", sopts.maxDetections,
                          kCountMin, kCountMax, sopts.maxDetections, error) ||
        !optBoundedInt32(options_z, "maxMaskExtent", sopts.maxMaskExtent, 1,
                          4096, sopts.maxMaskExtent, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }
    int32_t modelW, modelH, pad;
    if (!optBoundedInt32(options_z, "modelW", 640, kModelDimMin, kModelDimMax,
                          modelW, error) ||
        !optBoundedInt32(options_z, "modelH", 640, kModelDimMin, kModelDimMax,
                          modelH, error) ||
        !optBoundedInt32(options_z, "pad", 114, kPadMin, kPadMax, pad, error)) {
        throwDecodeError(error);
        RETURN_THROWS();
    }

    try {
        ortv::ModelInput input =
            ortv::letterboxRgb(*self->buffer, modelW, modelH, pad);

        BridgeOptions boptsAbi;
        boptsAbi.dtype = PHP_ORT_TENSOR_FLOAT;
        boptsAbi.layout = PHP_ORT_LAYOUT_NONE;
        boptsAbi.channels = 3;
        php_ort_tensor_options_v1 abi;
        fillAbiOptions(boptsAbi, abi);

        std::vector<int64_t> shape = {1, 3, input.height, input.width};
        ortv::CoreChainResult chain = ortv::runOnBuffer(
            session_z, input.data.data(), input.data.size() * sizeof(float),
            shape.data(), shape.size(), &abi);
        if (!chain.runOk || chain.outputs.empty() || !chain.bytesOk) {
            throwDecodeError(chain.error.empty() ? "inference failed" : chain.error);
            RETURN_THROWS();
        }

        const ortv::CoreOutput *predOut = nullptr;
        const ortv::CoreOutput *protoOut = nullptr;
        for (const ortv::CoreOutput &out : chain.outputs) {
            if (!out.valid || out.dtype != PHP_ORT_TENSOR_FLOAT) continue;
            if (out.shape.size() == 4) protoOut = &out;
            else if (out.shape.size() == 3) predOut = &out;
        }
        if (predOut == nullptr || protoOut == nullptr) {
            if (chain.outputs.size() >= 2 && chain.outputs[0].valid &&
                chain.outputs[1].valid) {
                predOut = &chain.outputs[0];
                protoOut = &chain.outputs[1];
            } else {
                throwDecodeError("segmenter: expected predictions [1,ch,anchors] "
                                 "and prototypes [1,32,h,w] outputs");
                RETURN_THROWS();
            }
        }

        std::string headErr;
        size_t predFloats = 0, protoFloats = 0;
        if (!floatBufferOk(predOut->shape, predOut->bytes.size(), predFloats, headErr) ||
            !floatBufferOk(protoOut->shape, protoOut->bytes.size(), protoFloats, headErr)) {
            throwDecodeError(headErr);
            RETURN_THROWS();
        }

        std::vector<float> pred(predFloats), proto(protoFloats);
        std::memcpy(pred.data(), predOut->bytes.data(), predFloats * sizeof(float));
        std::memcpy(proto.data(), protoOut->bytes.data(), protoFloats * sizeof(float));

        std::vector<ortv::Segmentation> segs = ortv::segmentYolo(
            pred.data(), predOut->shape, proto.data(), protoOut->shape,
            input.geo, sopts);
        array_init(return_value);
        for (const ortv::Segmentation &s : segs) {
            zval row;
            array_init(&row);
            add_assoc_long(&row, "classId", s.classId);
            add_assoc_double(&row, "score", s.score);
            add_assoc_double(&row, "x1", s.x1);
            add_assoc_double(&row, "y1", s.y1);
            add_assoc_double(&row, "x2", s.x2);
            add_assoc_double(&row, "y2", s.y2);
            add_assoc_long(&row, "width", s.width);
            add_assoc_long(&row, "height", s.height);
            add_assoc_stringl(&row, "mask",
                              reinterpret_cast<const char *>(s.mask.data()),
                              s.mask.size());
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Ocr, detectLines) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(2, 3)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    OcrDetectOptions dopts;
    std::string ocrErr;
    if (!optBoundedInt32(options_z, "modelW", dopts.modelW, kModelDimMin,
                          kModelDimMax, dopts.modelW, ocrErr) ||
        !optBoundedInt32(options_z, "modelH", dopts.modelH, kModelDimMin,
                          kModelDimMax, dopts.modelH, ocrErr) ||
        !optBoundedInt32(options_z, "pad", dopts.pad, kPadMin, kPadMax,
                          dopts.pad, ocrErr) ||
        !optBoundedInt32(options_z, "minSize", dopts.minSize, kCountMin,
                          kPixelMax, dopts.minSize, ocrErr) ||
        !optBoundedInt32(options_z, "maxDet", dopts.maxDet, kCountMin,
                          kCountMax, dopts.maxDet, ocrErr)) {
        throwDecodeError(ocrErr);
        RETURN_THROWS();
    }
    dopts.conf = static_cast<float>(optDouble(options_z, "conf", dopts.conf));
    dopts.unclipRatio =
        static_cast<float>(optDouble(options_z, "unclipRatio", dopts.unclipRatio));
    if (!std::isfinite(dopts.conf) || dopts.conf < 0.0f || dopts.conf > 1.0f) {
        throwDecodeError("conf must be a finite value in [0, 1]");
        RETURN_THROWS();
    }
    if (!std::isfinite(dopts.unclipRatio) || dopts.unclipRatio <= 0.0f) {
        throwDecodeError("unclipRatio must be a finite positive value");
        RETURN_THROWS();
    }

    try {
        ortv::ModelInput input = ortv::letterboxRgb(
            *self->buffer, dopts.modelW, dopts.modelH, dopts.pad);

        std::vector<float> head;
        std::vector<int64_t> shape;
        std::string err;
        if (!runSessionHead(session_z, input.data, input.height, input.width,
                            head, shape, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }

        int64_t height = 0;
        int64_t width = 0;
        if (shape.size() == 4 && shape[0] == 1 && shape[1] == 1) {
            height = shape[2];
            width = shape[3];
        } else if (shape.size() == 3 && shape[0] == 1) {
            height = shape[1];
            width = shape[2];
        } else {
            throwDecodeError("DB map shape must be [1, 1, H, W] or [1, H, W]");
            RETURN_THROWS();
        }
        if (height <= 0 || width <= 0) {
            throwDecodeError("DB map axes must be positive");
            RETURN_THROWS();
        }
        size_t elements = 0;
        if (!shapeElementCount(shape, elements, err)) {
            throwDecodeError(err);
            RETURN_THROWS();
        }
        if (head.size() != elements) {
            throwDecodeError("map byte size does not match shape");
            RETURN_THROWS();
        }

        ortv::DbDetectionOptions db;
        db.scoreThreshold = dopts.conf;
        db.unclipRatio = dopts.unclipRatio;
        db.minSize = dopts.minSize;
        db.maxDetections = dopts.maxDet;
        std::vector<ortv::TextRegion> regions =
            ortv::detectPaddleDb(head.data(), height, width, input.geo, db);

        array_init(return_value);
        for (const ortv::TextRegion &r : regions) {
            appendTextRegion(return_value, r);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Ocr, recognize) {
    zval *session_z = nullptr;
    zval *image_z = nullptr;
    zval *charset_z = nullptr;
    zval *regions_z = nullptr;
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(4, 5)
        Z_PARAM_ZVAL(session_z)
        Z_PARAM_OBJECT_OF_CLASS(image_z, image_ce)
        Z_PARAM_ARRAY(charset_z)
        Z_PARAM_ARRAY(regions_z)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = imageObjectFromZendObject(Z_OBJ_P(image_z));
    if (self->buffer == nullptr) {
        throwDecodeError("image is not decoded");
        RETURN_THROWS();
    }

    std::vector<std::string> charset;
    std::string err;
    if (!parseCharset(charset_z, charset, err)) {
        throwDecodeError(err);
        RETURN_THROWS();
    }

    OcrRecognizeOptions ropts;
    if (!optBoundedInt32(options_z, "height", ropts.height, kModelDimMin,
                          kModelDimMax, ropts.height, err) ||
        !optBoundedInt32(options_z, "width", ropts.width, 0,
                          kModelDimMax, ropts.width, err) ||
        !optBoundedInt32(options_z, "minWidth", ropts.minWidth, kCountMin,
                          kPixelMax, ropts.minWidth, err) ||
        !optBoundedInt32(options_z, "maxWidth", ropts.maxWidth, kCountMin,
                          kPixelMax, ropts.maxWidth, err) ||
        !optBoundedInt32(options_z, "blankIndex", ropts.blankIndex, 0,
                          kEmbedDimMax, ropts.blankIndex, err)) {
        throwDecodeError(err);
        RETURN_THROWS();
    }
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *soft = zend_hash_str_find(Z_ARRVAL_P(options_z), "softmax",
                                        sizeof("softmax") - 1);
        ropts.softmax = soft != nullptr && zend_is_true(soft);
        ropts.scale = static_cast<float>(optDouble(options_z, "scale", ropts.scale));
        ropts.minScore = static_cast<float>(optDouble(options_z, "minScore", ropts.minScore));

        zval *mean = zend_hash_str_find(Z_ARRVAL_P(options_z), "mean", sizeof("mean") - 1);
        if (mean != nullptr && Z_TYPE_P(mean) == IS_ARRAY &&
            Z_ARRVAL_P(mean)->nNumOfElements == 3) {
            ropts.mean.clear();
            zval *mv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(mean), mv) {
                ropts.mean.push_back(static_cast<float>(zval_get_double(mv)));
            }
            ZEND_HASH_FOREACH_END();
        }
        zval *sd = zend_hash_str_find(Z_ARRVAL_P(options_z), "std", sizeof("std") - 1);
        if (sd != nullptr && Z_TYPE_P(sd) == IS_ARRAY &&
            Z_ARRVAL_P(sd)->nNumOfElements == 3) {
            ropts.stdDev.clear();
            zval *sv;
            ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sd), sv) {
                ropts.stdDev.push_back(static_cast<float>(zval_get_double(sv)));
            }
            ZEND_HASH_FOREACH_END();
        }
    }

    if (!std::isfinite(ropts.minScore) || ropts.minScore < 0.0f ||
        ropts.minScore > 1.0f) {
        throwDecodeError("minScore must be a finite value in [0, 1]");
        RETURN_THROWS();
    }

    OcrClassifierConfig cls;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *clsSession = zend_hash_str_find(
            Z_ARRVAL_P(options_z), "classifierSession",
            sizeof("classifierSession") - 1);
        zval *clsLabels = zend_hash_str_find(
            Z_ARRVAL_P(options_z), "classifierLabels",
            sizeof("classifierLabels") - 1);
        if (clsSession != nullptr && clsLabels != nullptr &&
            Z_TYPE_P(clsLabels) == IS_ARRAY) {
            if (!parseCharset(clsLabels, cls.labels, err)) {
                throwDecodeError(err);
                RETURN_THROWS();
            }
            if (!cls.labels.empty()) {
                cls.session = clsSession;
                cls.active = true;
                if (!optBoundedInt32(options_z, "classifierWidth", cls.width, 1,
                                      4096, cls.width, err) ||
                    !optBoundedInt32(options_z, "classifierHeight", cls.height, 1,
                                      4096, cls.height, err)) {
                    throwDecodeError(err);
                    RETURN_THROWS();
                }
                zval *csoft = zend_hash_str_find(
                    Z_ARRVAL_P(options_z), "classifierSoftmax",
                    sizeof("classifierSoftmax") - 1);
                cls.softmax =
                    csoft == nullptr ? cls.softmax : zend_is_true(csoft);
                cls.minScore = static_cast<float>(
                    optDouble(options_z, "classifierMinScore", cls.minScore));
                if (!optBoundedInt32(options_z, "classifierMinSize", cls.minSize, 0,
                                      kPixelMax, cls.minSize, err)) {
                    throwDecodeError(err);
                    RETURN_THROWS();
                }
            }
        }
    }

    if (!std::isfinite(cls.minScore) || cls.minScore < 0.0f ||
        cls.minScore > 1.0f) {
        throwDecodeError("classifierMinScore must be a finite value in [0, 1]");
        RETURN_THROWS();
    }

    if (ropts.height <= 0) {
        throwDecodeError("recognition height must be positive");
        RETURN_THROWS();
    }
    if (ropts.maxWidth < ropts.minWidth || ropts.maxWidth < 320) {
        throwDecodeError("maxWidth must be at least minWidth and 320");
        RETURN_THROWS();
    }

    try {
        array_init(return_value);
        zval *region;
        ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(regions_z), region) {
            std::array<ortv::QuadPoint, 4> quad;
            if (!parseRegionQuad(region, quad, err)) {
                throwDecodeError(err);
                RETURN_THROWS();
            }
            clampQuad(quad, self->buffer->width, self->buffer->height);

            const double boxW = edgeLength(quad[0], quad[1]);
            const double boxH = edgeLength(quad[0], quad[3]);
            if (!(boxW > 0.0) || !(boxH > 0.0)) {
                throwDecodeError("quad has no usable extent");
                RETURN_THROWS();
            }

            int32_t rotation = 0;
            const bool clsEligible = cls.active &&
                (cls.minSize <= 0 ||
                 std::min(boxW, boxH) >= static_cast<double>(cls.minSize));
            if (clsEligible) {
                ortv::WarpOptions cw;
                cw.width = cls.width;
                cw.height = cls.height;
                cw.normalize.scale = ropts.scale;
                cw.normalize.mean = ropts.mean;
                cw.normalize.stdDev = ropts.stdDev;
                ortv::WarpTensor cwarp =
                    ortv::warpQuadToTensor(*self->buffer, quad, cw);
                std::vector<float> chead;
                std::vector<int64_t> cshape;
                if (!runSessionHead(cls.session, cwarp.data, cwarp.height,
                                    cwarp.width, chead, cshape, err)) {
                    throwDecodeError(err);
                    RETURN_THROWS();
                }
                int64_t n = 0;
                if (cshape.size() == 1) {
                    n = cshape[0];
                } else if (cshape.size() == 2 && cshape[0] == 1) {
                    n = cshape[1];
                } else {
                    throwDecodeError("classifier head shape must be [N] or [1, N]");
                    RETURN_THROWS();
                }
                if (chead.size() != static_cast<size_t>(n)) {
                    throwDecodeError("classifier head byte size does not match shape");
                    RETURN_THROWS();
                }
                ortv::ClassifyOptions copts;
                copts.softmax = cls.softmax;
                ortv::Classification top =
                    ortv::classifyTop(chead.data(), n, cls.labels, copts);
                if (top.index == 1 && top.score >= cls.minScore) {
                    rotation = 180;
                    quad = rotateQuad180(quad);
                }
            }

            // Split an over-wide strip into horizontal sub-quads before warping;
            // each sub-strip keeps the per-line width cap and the decoded texts
            // are joined in order.
            int32_t slices = 1;
            if (ropts.width <= 0) {
                const double target =
                    static_cast<double>(ropts.height) * (boxW / boxH);
                if (!std::isfinite(target) || target <= 0.0) {
                    throwDecodeError("crop has an invalid aspect ratio");
                    RETURN_THROWS();
                }
                if (target > static_cast<double>(ropts.maxWidth)) {
                    slices = static_cast<int32_t>(std::ceil(target / ropts.maxWidth));
                    slices = std::max(slices, 2);
                }
            }

            std::string joinedText;
            double scoreSum = 0.0;
            int32_t accepted = 0;

            for (int32_t k = 0; k < slices; ++k) {
                std::array<ortv::QuadPoint, 4> sub = quad;
                double subW = boxW;
                if (slices > 1) {
                    const double s = static_cast<double>(k) / slices;
                    const double e = static_cast<double>(k + 1) / slices;
                    const ortv::QuadPoint tl = lerpPoint(quad[0], quad[1], s);
                    const ortv::QuadPoint tr = lerpPoint(quad[0], quad[1], e);
                    const ortv::QuadPoint br = lerpPoint(quad[3], quad[2], e);
                    const ortv::QuadPoint bl = lerpPoint(quad[3], quad[2], s);
                    sub = {{tl, tr, br, bl}};
                    subW = boxW / slices;
                }

                int32_t width = ropts.width;
                if (width <= 0) {
                    const double target =
                        static_cast<double>(ropts.height) * (subW / boxH);
                    if (!std::isfinite(target) || target <= 0.0) {
                        throwDecodeError("crop has an invalid aspect ratio");
                        RETURN_THROWS();
                    }
                    const double rounded = std::max(
                        std::ceil(target), static_cast<double>(ropts.minWidth));
                    if (rounded > static_cast<double>(ropts.maxWidth)) {
                        throwDecodeError("crop needs width beyond input maxWidth");
                        RETURN_THROWS();
                    }
                    width = static_cast<int32_t>(rounded);
                }

                ortv::WarpOptions wopts;
                wopts.width = width;
                wopts.height = ropts.height;
                wopts.normalize.scale = ropts.scale;
                wopts.normalize.mean = ropts.mean;
                wopts.normalize.stdDev = ropts.stdDev;
                ortv::WarpTensor warp =
                    ortv::warpQuadToTensor(*self->buffer, sub, wopts);

                std::vector<float> head;
                std::vector<int64_t> shape;
                if (!runSessionHead(session_z, warp.data, warp.height, warp.width,
                                    head, shape, err)) {
                    throwDecodeError(err);
                    RETURN_THROWS();
                }

                int64_t steps = 0;
                int64_t classes = 0;
                if (shape.size() == 3 && shape[0] == 1) {
                    steps = shape[1];
                    classes = shape[2];
                } else if (shape.size() == 2) {
                    steps = shape[0];
                    classes = shape[1];
                } else {
                    throwDecodeError(
                        "recognition head shape must be [1, T, C] or [T, C]");
                    RETURN_THROWS();
                }
                if (steps <= 0 || classes <= 0) {
                    throwDecodeError("recognition head axes must be positive");
                    RETURN_THROWS();
                }
                size_t elements = 0;
                if (!shapeElementCount(shape, elements, err)) {
                    throwDecodeError(err);
                    RETURN_THROWS();
                }
                if (head.size() != elements) {
                    throwDecodeError("head byte size does not match shape");
                    RETURN_THROWS();
                }

                ortv::CtcOptions ctc;
                ctc.blankIndex = ropts.blankIndex;
                ctc.softmax = ropts.softmax;
                ortv::Recognition rec =
                    ortv::decodeCtc(head.data(), steps, classes, charset, ctc);

                if (rec.score < ropts.minScore || rec.text.empty()) {
                    continue;
                }
                joinedText += rec.text;
                scoreSum += rec.score;
                ++accepted;
            }

            if (accepted == 0) {
                continue;
            }

            double x1 = quad[0].x, y1 = quad[0].y, x2 = quad[0].x, y2 = quad[0].y;
            for (const ortv::QuadPoint &p : quad) {
                x1 = std::min(x1, static_cast<double>(p.x));
                y1 = std::min(y1, static_cast<double>(p.y));
                x2 = std::max(x2, static_cast<double>(p.x));
                y2 = std::max(y2, static_cast<double>(p.y));
            }

            ortv::OcrLine line;
            line.text = joinedText;
            line.score = static_cast<float>(scoreSum / accepted);
            line.rotation = rotation;
            line.box.quad = quad;
            line.box.x1 = static_cast<float>(x1);
            line.box.y1 = static_cast<float>(y1);
            line.box.x2 = static_cast<float>(x2);
            line.box.y2 = static_cast<float>(y2);
            appendTextLine(return_value, line);
        }
        ZEND_HASH_FOREACH_END();
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_TextRegion, x1) {
    auto *self = regionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->region == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->region->x1);
}

PHP_METHOD(OnnxRuntime_Vision_TextRegion, y1) {
    auto *self = regionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->region == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->region->y1);
}

PHP_METHOD(OnnxRuntime_Vision_TextRegion, x2) {
    auto *self = regionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->region == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->region->x2);
}

PHP_METHOD(OnnxRuntime_Vision_TextRegion, y2) {
    auto *self = regionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->region == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->region->y2);
}

PHP_METHOD(OnnxRuntime_Vision_TextRegion, score) {
    auto *self = regionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->region == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->region->score);
}

PHP_METHOD(OnnxRuntime_Vision_TextRegion, quad) {
    auto *self = regionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->region == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    appendRegionQuad(return_value, *self->region);
}

PHP_METHOD(OnnxRuntime_Vision_TextLine, text) {
    auto *self = lineObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->line == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_STRINGL(self->line->text.c_str(),
                   static_cast<int>(self->line->text.size()));
}

PHP_METHOD(OnnxRuntime_Vision_TextLine, score) {
    auto *self = lineObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->line == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->line->score);
}

PHP_METHOD(OnnxRuntime_Vision_TextLine, rotation) {
    auto *self = lineObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->line == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_LONG(self->line->rotation);
}

PHP_METHOD(OnnxRuntime_Vision_TextLine, box) {
    auto *self = lineObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->line == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_OBJ(buildTextRegion(self->line->box));
}

PHP_METHOD(OnnxRuntime_Vision_Detection, x1) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->det->x1);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, y1) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->det->y1);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, x2) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->det->x2);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, y2) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->det->y2);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, score) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_DOUBLE(self->det->score);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, classId) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_LONG(self->det->classId);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, className) {
    auto *self = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->det == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    if (self->det->className.empty()) {
        RETURN_NULL();
    }
    RETURN_STRINGL(self->det->className.c_str(),
                   static_cast<int>(self->det->className.size()));
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, imageWidth) {
    auto *self = resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->result == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_LONG(self->result->imageW);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, imageHeight) {
    auto *self = resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->result == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_LONG(self->result->imageH);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, modelWidth) {
    auto *self = resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->result == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_LONG(self->result->modelW);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, modelHeight) {
    auto *self = resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->result == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    RETURN_LONG(self->result->modelH);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, detections) {
    auto *self = resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->result == nullptr) {
        throwDecodeError("object is empty");
        RETURN_THROWS();
    }
    appendDetections(return_value, *self->result);
}

static bool validateTrackedBox(const ortv::TrackedBox &box, std::string &error) {
    if (!std::isfinite(box.x1) || !std::isfinite(box.y1) ||
        !std::isfinite(box.x2) || !std::isfinite(box.y2)) {
        error = "detection coordinates must be finite numbers";
        return false;
    }
    if (!(box.x2 > box.x1) || !(box.y2 > box.y1)) {
        error = "detection box must have x2 > x1 and y2 > y1";
        return false;
    }
    if (!std::isfinite(box.score) || box.score < 0.0f || box.score > 1.0f) {
        error = "detection score must be a finite value in [0, 1]";
        return false;
    }
    return true;
}

static bool parseTrackedBox(zval *zv, ortv::TrackedBox &out, std::string &error) {
    if (Z_TYPE_P(zv) == IS_OBJECT) {
        if (Z_OBJCE_P(zv) != detection_ce) {
            error = "detection must be a Detection object or an array";
            return false;
        }
        auto *obj = detectionObjectFromZendObject(Z_OBJ_P(zv));
        if (obj->det == nullptr) {
            error = "detection object is empty";
            return false;
        }
        out.x1 = obj->det->x1;
        out.y1 = obj->det->y1;
        out.x2 = obj->det->x2;
        out.y2 = obj->det->y2;
        out.score = obj->det->score;
        out.classId = obj->det->classId;
        out.className = obj->det->className;
        return validateTrackedBox(out, error);
    }
    if (Z_TYPE_P(zv) != IS_ARRAY) {
        error = "detection must be a Detection object or an array";
        return false;
    }
    HashTable *ht = Z_ARRVAL_P(zv);
    auto find = [&](const char *k) -> zval * {
        return zend_hash_str_find(ht, k, std::strlen(k));
    };
    zval *x1 = find("x1"), *y1 = find("y1"), *x2 = find("x2"), *y2 = find("y2");
    zval *x0 = find("x0"), *y0 = find("y0");
    if (x1 == nullptr || y1 == nullptr || x2 == nullptr || y2 == nullptr) {
        if (x0 != nullptr && y0 != nullptr && x1 != nullptr && y1 != nullptr) {
            // x0/y0 are the top-left and x1/y1 the bottom-right; move the old
            // x1/y1 to x2/y2 before overwriting x1/y1 with x0/y0.
            x2 = x1;
            y2 = y1;
            x1 = x0;
            y1 = y0;
        } else {
            error = "detection array needs x1/y1/x2/y2 (or x0/y0/x1/y1)";
            return false;
        }
    }
    out.x1 = static_cast<float>(zval_get_double(x1));
    out.y1 = static_cast<float>(zval_get_double(y1));
    out.x2 = static_cast<float>(zval_get_double(x2));
    out.y2 = static_cast<float>(zval_get_double(y2));
    if (zval *sv = find("score")) out.score = static_cast<float>(zval_get_double(sv));
    if (zval *cv = find("classId")) {
        const zend_long cid = zval_get_long(cv);
        if (cid < static_cast<zend_long>(std::numeric_limits<int32_t>::min()) ||
            cid > static_cast<zend_long>(std::numeric_limits<int32_t>::max())) {
            error = "classId is out of the int32 range";
            return false;
        }
        out.classId = static_cast<int32_t>(cid);
    }
    if (zval *nv = find("className")) {
        out.className = Z_TYPE_P(nv) == IS_STRING ? Z_STRVAL_P(nv) : "";
    }
    return validateTrackedBox(out, error);
}

PHP_METHOD(OnnxRuntime_Vision_Tracker, __construct) {
    zval *options_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(0, 1)
        Z_PARAM_OPTIONAL
        Z_PARAM_ARRAY_OR_NULL(options_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = trackerObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    ortv::TrackerOptions opts;
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        HashTable *ht = Z_ARRVAL_P(options_z);
        if (zval *v = zend_hash_str_find(ht, "iouThreshold",
                                         sizeof("iouThreshold") - 1)) {
            opts.iouThreshold = static_cast<float>(zval_get_double(v));
        }
        if (zval *v = zend_hash_str_find(ht, "requireSameClass",
                                          sizeof("requireSameClass") - 1)) {
            opts.requireSameClass = zend_is_true(v);
        }
    }
    std::string trkErr;
    if (!optBoundedInt32(options_z, "maxAge", opts.maxAge, 0, kCountMax,
                          opts.maxAge, trkErr)) {
        throwDecodeError(trkErr);
        RETURN_THROWS();
    }
    if (!std::isfinite(opts.iouThreshold) || opts.iouThreshold < 0.0f ||
        opts.iouThreshold > 1.0f) {
        throwDecodeError("iouThreshold must be finite and in [0, 1]");
        RETURN_THROWS();
    }
    delete self->tracker;
    self->tracker = nullptr;
    try {
        self->tracker = new ortv::Tracker(opts);
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

PHP_METHOD(OnnxRuntime_Vision_Tracker, update) {
    zval *dets_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ARRAY(dets_z)
    ZEND_PARSE_PARAMETERS_END();

    auto *self = trackerObjectFromZendObject(Z_OBJ_P(ZEND_THIS));
    if (self->tracker == nullptr) {
        throwDecodeError("tracker not initialized");
        RETURN_THROWS();
    }

    try {
        std::vector<ortv::TrackedBox> boxes;
        std::string error;
        HashTable *ht = Z_ARRVAL_P(dets_z);
        zval *boxZv;
        ZEND_HASH_FOREACH_VAL(ht, boxZv) {
            ortv::TrackedBox box;
            if (!parseTrackedBox(boxZv, box, error)) {
                throwDecodeError(error);
                RETURN_THROWS();
            }
            boxes.push_back(box);
        }
        ZEND_HASH_FOREACH_END();

        std::vector<ortv::TrackResult> results = self->tracker->update(boxes);
        array_init(return_value);
        for (const ortv::TrackResult &r : results) {
            zval row;
            array_init(&row);
            add_assoc_long(&row, "trackId", r.trackId);
            add_assoc_double(&row, "x1", r.box.x1);
            add_assoc_double(&row, "y1", r.box.y1);
            add_assoc_double(&row, "x2", r.box.x2);
            add_assoc_double(&row, "y2", r.box.y2);
            add_assoc_double(&row, "score", r.box.score);
            add_assoc_long(&row, "classId", r.box.classId);
            add_assoc_stringl(&row, "className", r.box.className.c_str(),
                              r.box.className.size());
            add_assoc_long(&row, "age", r.age);
            add_assoc_long(&row, "hits", r.hits);
            add_next_index_zval(return_value, &row);
        }
    } catch (...) {
        convertCppException();
        RETURN_THROWS();
    }
}

ZEND_BEGIN_ARG_INFO(arginfo_image_from_bytes, 0)
ZEND_ARG_INFO(0, data)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_image_from_stream, 0)
ZEND_ARG_INFO(0, stream)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_image_from_gd, 0)
ZEND_ARG_INFO(0, gdImage)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_image_from_imagick, 0)
ZEND_ARG_INFO(0, imagick)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_image_no_args, 0)
ZEND_END_ARG_INFO()

const zend_function_entry image_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Image, fromBytes, arginfo_image_from_bytes,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, fromStream, arginfo_image_from_stream,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, fromGd, arginfo_image_from_gd,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, fromImagick, arginfo_image_from_imagick,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, width, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Image, height, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Image, channels, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Image, toRgb, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Image, gdAvailable, arginfo_image_no_args,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, imagickAvailable, arginfo_image_no_args,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, gifAvailable, arginfo_image_no_args,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, avifAvailable, arginfo_image_no_args,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Image, webpAvailable, arginfo_image_no_args,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

ZEND_BEGIN_ARG_INFO_EX(arginfo_tracker_construct, 0, 0, 0)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_tracker_update, 0)
ZEND_ARG_INFO(0, detections)
ZEND_END_ARG_INFO()

const zend_function_entry tracker_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Tracker, __construct, arginfo_tracker_construct,
           ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Tracker, update, arginfo_tracker_update,
           ZEND_ACC_PUBLIC)
    PHP_FE_END
};

ZEND_BEGIN_ARG_INFO_EX(arginfo_detector_detect, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_detector_letterbox, 0, 0, 1)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_detector_decode_head, 0, 0, 2)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_detector_resize, 0)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, width)
ZEND_ARG_INFO(0, height)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_ocr_decode_recognition, 0, 0, 3)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, charset)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_ocr_decode_db, 0, 0, 2)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_ocr_detect_lines, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_ocr_recognize, 0, 0, 4)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, charset)
ZEND_ARG_INFO(0, regions)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_ocr_classify, 0, 0, 3)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, labels)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_classifier_classify, 0, 0, 3)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, labels)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_classifier_predict, 0, 0, 3)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, labels)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

const zend_function_entry classifier_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Classifier, classify, arginfo_classifier_classify,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Classifier, predict, arginfo_classifier_predict,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

ZEND_BEGIN_ARG_INFO_EX(arginfo_embedder_vector, 0, 0, 2)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_embedder_embed, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_embedder_embed_images, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, images)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

const zend_function_entry embedder_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Embedder, vector, arginfo_embedder_vector,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Embedder, embed, arginfo_embedder_embed,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Embedder, embedImages, arginfo_embedder_embed_images,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

ZEND_BEGIN_ARG_INFO_EX(arginfo_document_quad, 0, 0, 2)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_document_mask, 0, 0, 2)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_document_quad_session, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_document_mask_session, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_face_detect, 0, 0, 4)
ZEND_ARG_INFO(0, regressors)
ZEND_ARG_INFO(0, regressorShape)
ZEND_ARG_INFO(0, classifiers)
ZEND_ARG_INFO(0, classifierShape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_face_detect_faces, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_pose_detect, 0, 0, 2)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_pose_detect_session, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_segmenter_segment, 0, 0, 4)
ZEND_ARG_INFO(0, predictions)
ZEND_ARG_INFO(0, predictionShape)
ZEND_ARG_INFO(0, prototypes)
ZEND_ARG_INFO(0, prototypeShape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_segmenter_segment_session, 0, 0, 2)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

const zend_function_entry document_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Document, detectQuad, arginfo_document_quad,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Document, detectMask, arginfo_document_mask,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Document, detectQuadSession,
           arginfo_document_quad_session, ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Document, detectMaskSession,
           arginfo_document_mask_session, ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

ZEND_BEGIN_ARG_INFO_EX(arginfo_face_recognize, 0, 0, 3)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, faces)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

const zend_function_entry face_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Face, detect, arginfo_face_detect,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Face, detectFaces, arginfo_face_detect_faces,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Face, recognize, arginfo_face_recognize,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

const zend_function_entry pose_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Pose, detect, arginfo_pose_detect,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Pose, detectSession, arginfo_pose_detect_session,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

const zend_function_entry segmenter_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Segmenter, segment, arginfo_segmenter_segment,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Segmenter, segmentSession,
           arginfo_segmenter_segment_session, ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

const zend_function_entry detector_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Detector, detect, arginfo_detector_detect,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Detector, letterboxInfo, arginfo_detector_letterbox,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Detector, resizeRgb, arginfo_detector_resize,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Detector, decodeHead, arginfo_detector_decode_head,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

const zend_function_entry detection_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Detection, x1, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Detection, y1, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Detection, x2, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Detection, y2, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Detection, score, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Detection, classId, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_Detection, className, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_FE_END
};

const zend_function_entry detection_result_methods[] = {
    PHP_ME(OnnxRuntime_Vision_DetectionResult, imageWidth, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_DetectionResult, imageHeight, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_DetectionResult, modelWidth, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_DetectionResult, modelHeight, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_DetectionResult, detections, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_FE_END
};

const zend_function_entry text_region_methods[] = {
    PHP_ME(OnnxRuntime_Vision_TextRegion, x1, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextRegion, y1, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextRegion, x2, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextRegion, y2, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextRegion, score, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextRegion, quad, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_FE_END
};

const zend_function_entry text_line_methods[] = {
    PHP_ME(OnnxRuntime_Vision_TextLine, text, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextLine, score, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextLine, rotation, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_ME(OnnxRuntime_Vision_TextLine, box, arginfo_image_no_args, ZEND_ACC_PUBLIC)
    PHP_FE_END
};

const zend_function_entry ocr_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Ocr, decodeRecognitionHead,
           arginfo_ocr_decode_recognition,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Ocr, decodeDbHead, arginfo_ocr_decode_db,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Ocr, detectLines, arginfo_ocr_detect_lines,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Ocr, recognize, arginfo_ocr_recognize,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Ocr, classifyHead, arginfo_ocr_classify,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_FE_END
};

}  // namespace

PHP_MINIT_FUNCTION(ort_vision) {
    zend_class_entry ce;

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "DecodeException", nullptr);
    decode_exception_ce =
        zend_register_internal_class_ex(&ce, spl_ce_RuntimeException);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Image", image_methods);
    image_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Detector", detector_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Detection", detection_methods);
    detection_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "DetectionResult",
                        detection_result_methods);
    detection_result_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "TextRegion", text_region_methods);
    text_region_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "TextLine", text_line_methods);
    text_line_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Ocr", ocr_methods);
    ocr_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Tracker", tracker_methods);
    tracker_ce = registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Classifier", classifier_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Embedder", embedder_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Document", document_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Face", face_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Pose", pose_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Segmenter", segmenter_methods);
    registerClassWithFlags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    std::memcpy(&image_handlers, zend_get_std_object_handlers(),
                sizeof(image_handlers));
    image_handlers.offset = offsetof(ortv::zend::ImageObject, std);
    image_handlers.free_obj = imageFreeObject;
    image_handlers.clone_obj = imageCloneObject;
    image_ce->create_object = imageCreateObject;

    std::memcpy(&detection_handlers, zend_get_std_object_handlers(),
                sizeof(detection_handlers));
    detection_handlers.offset = offsetof(ortv::zend::DetectionObject, std);
    detection_handlers.free_obj = detectionFreeObject;
    detection_handlers.clone_obj = detectionCloneObject;
    detection_ce->create_object = detectionCreateObject;

    std::memcpy(&result_handlers, zend_get_std_object_handlers(),
                sizeof(result_handlers));
    result_handlers.offset = offsetof(ortv::zend::DetectionResultObject, std);
    result_handlers.free_obj = resultFreeObject;
    result_handlers.clone_obj = resultCloneObject;
    detection_result_ce->create_object = resultCreateObject;

    std::memcpy(&region_handlers, zend_get_std_object_handlers(),
                sizeof(region_handlers));
    region_handlers.offset = offsetof(ortv::zend::TextRegionObject, std);
    region_handlers.free_obj = regionFreeObject;
    region_handlers.clone_obj = regionCloneObject;
    text_region_ce->create_object = regionCreateObject;

    std::memcpy(&line_handlers, zend_get_std_object_handlers(),
                sizeof(line_handlers));
    line_handlers.offset = offsetof(ortv::zend::TextLineObject, std);
    line_handlers.free_obj = lineFreeObject;
    line_handlers.clone_obj = lineCloneObject;
    text_line_ce->create_object = lineCreateObject;

    std::memcpy(&tracker_handlers, zend_get_std_object_handlers(),
                sizeof(tracker_handlers));
    tracker_handlers.offset = offsetof(ortv::zend::TrackerObject, std);
    tracker_handlers.free_obj = trackerFreeObject;
    tracker_handlers.clone_obj = trackerCloneObject;
    tracker_ce->create_object = trackerCreateObject;

    return SUCCESS;
}

PHP_RINIT_FUNCTION(ort_vision) {
#if defined(ZTS) && defined(COMPILE_DL_ORT_VISION)
    ZEND_TSRMLS_CACHE_UPDATE();
#endif
    return SUCCESS;
}

PHP_MSHUTDOWN_FUNCTION(ort_vision) {
    ortv::coreResetCache();
    return SUCCESS;
}

PHP_MINFO_FUNCTION(ort_vision) {
    php_info_print_table_start();
    php_info_print_table_header(2, "ort_vision", "value");
    /* Report the build status only; do not resolve the GD symbol here.  The
     * actual availability is probed lazily by Image::gdAvailable() / fromGd(). */
    php_info_print_table_row(2, "GD adapter", "compiled in; resolved at first use");
    php_info_print_table_end();
}

zend_module_entry ort_vision_module_entry = {
    STANDARD_MODULE_HEADER,
    PHP_ORT_VISION_EXTNAME,
    nullptr, /* functions */
    PHP_MINIT(ort_vision),
    PHP_MSHUTDOWN(ort_vision),
    PHP_RINIT(ort_vision),
    nullptr, /* RSHUTDOWN */
    PHP_MINFO(ort_vision),
    PHP_ORT_VISION_VERSION,
    STANDARD_MODULE_PROPERTIES,
};

#ifdef COMPILE_DL_ORT_VISION
#ifdef ZTS
ZEND_TSRMLS_CACHE_DEFINE()
#endif
ZEND_GET_MODULE(ort_vision)
#endif
