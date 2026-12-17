#include "php_ort_vision.h"

#include <algorithm>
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
#include "gd_adapter.h"
#include "imagick_adapter.h"
#include "core_bridge.h"
#include "preprocess.h"
#include "detection.h"
#include "recognition.h"
#include "db_detection.h"
#include "vision_error.h"

namespace {

zend_class_entry *image_ce = nullptr;
zend_class_entry *detection_ce = nullptr;
zend_class_entry *detection_result_ce = nullptr;
zend_class_entry *ocr_ce = nullptr;
zend_class_entry *decode_exception_ce = nullptr;
zend_object_handlers image_handlers;
zend_object_handlers detection_handlers;
zend_object_handlers result_handlers;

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
            auto *copy = new ortv::ImageBuffer();
            copy->width = src.width;
            copy->height = src.height;
            copy->channels = src.channels;
            copy->rowStride = src.rowStride;
            copy->data.reset(new uint8_t[src.byteSize()]);
            std::memcpy(copy->data.get(), src.data.get(), src.byteSize());
            target->buffer = copy;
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
    detectionObjectFromZendObject(object)->det = new ortv::Detection(det);
    return object;
}

static zend_object *buildDetectionResult(const ortv::DetectionResult &result) {
    zend_object *object = resultCreateObject(detection_result_ce);
    resultObjectFromZendObject(object)->result = new ortv::DetectionResult(result);
    return object;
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

bool parseDetectorOptions(zval *zv, DetectorOptions &opts, std::string &error) {
    if (zv == nullptr || Z_TYPE_P(zv) == IS_NULL) {
        return true;
    }
    if (Z_TYPE_P(zv) != IS_ARRAY) {
        error = "options must be an array";
        return false;
    }
    HashTable *ht = Z_ARRVAL_P(zv);

    zval *modelW = zend_hash_str_find(ht, "modelW", sizeof("modelW") - 1);
    if (modelW != nullptr) opts.modelW = static_cast<int32_t>(zval_get_long(modelW));
    zval *modelH = zend_hash_str_find(ht, "modelH", sizeof("modelH") - 1);
    if (modelH != nullptr) opts.modelH = static_cast<int32_t>(zval_get_long(modelH));
    zval *classes = zend_hash_str_find(ht, "classes", sizeof("classes") - 1);
    if (classes != nullptr) opts.classes = static_cast<int32_t>(zval_get_long(classes));
    zval *maxDet = zend_hash_str_find(ht, "maxDet", sizeof("maxDet") - 1);
    if (maxDet != nullptr) opts.maxDet = static_cast<int32_t>(zval_get_long(maxDet));
    zval *pad = zend_hash_str_find(ht, "pad", sizeof("pad") - 1);
    if (pad != nullptr) opts.pad = static_cast<int32_t>(zval_get_long(pad));
    zval *conf = zend_hash_str_find(ht, "conf", sizeof("conf") - 1);
    if (conf != nullptr) opts.conf = static_cast<float>(zval_get_double(conf));
    zval *iou = zend_hash_str_find(ht, "iou", sizeof("iou") - 1);
    if (iou != nullptr) opts.iou = static_cast<float>(zval_get_double(iou));
    zval *e2e = zend_hash_str_find(ht, "endToEnd", sizeof("endToEnd") - 1);
    if (e2e != nullptr) opts.endToEnd = zend_is_true(e2e);

    if (opts.modelW <= 0 || opts.modelH <= 0 || opts.classes <= 0) {
        error = "modelW, modelH and classes must be positive";
        return false;
    }
    if (opts.pad < 0 || opts.pad > 255) {
        error = "pad must be in 0..255";
        return false;
    }
    return true;
}

long optLong(zval *opts, const char *key, long def) {
    if (opts == nullptr || Z_TYPE_P(opts) != IS_ARRAY) return def;
    zval *v = zend_hash_str_find(Z_ARRVAL_P(opts), key, std::strlen(key));
    return v == nullptr ? def : zval_get_long(v);
}

double optDouble(zval *opts, const char *key, double def) {
    if (opts == nullptr || Z_TYPE_P(opts) != IS_ARRAY) return def;
    zval *v = zend_hash_str_find(Z_ARRVAL_P(opts), key, std::strlen(key));
    return v == nullptr ? def : zval_get_double(v);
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

void fillAbiOptions(const BridgeOptions &opts,
                    php_ort_tensor_options_v1 &abi) {
    std::memset(&abi, 0, sizeof(abi));
    abi.struct_size = sizeof(abi);
    abi.abi_version = PHP_ORT_CORE_ABI_VERSION;
    abi.layout = opts.layout;
    abi.source_type = opts.dtype;
    abi.target_type = opts.dtype;
    abi.scale = 1.0;
    abi.mean = nullptr;
    abi.std = nullptr;
    abi.channels = opts.channels;
}

void appendDetections(zval *rows, const ortv::DetectionResult &det) {
    array_init(rows);
    for (const auto &d : det.detections) {
        zval row;
        object_init_ex(&row, detection_ce);
        detectionObjectFromZendObject(Z_OBJ_P(&row))->det = new ortv::Detection(d);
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
        throwDecodeError(error);
        RETURN_THROWS();
    }
    RETURN_ZVAL(&result, 1, 0);
}

PHP_METHOD(OnnxRuntime_Vision_Image, fromStream) {
    zval *stream_z = nullptr;
    ZEND_PARSE_PARAMETERS_START(1, 1)
        Z_PARAM_ZVAL(stream_z)
    ZEND_PARSE_PARAMETERS_END();

    php_stream *stream;
    php_stream_from_zval(stream, stream_z);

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
        throwDecodeError(error);
        RETURN_THROWS();
    }
    RETURN_ZVAL(&result, 1, 0);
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
        convertCppException();
        RETURN_THROWS();
    }
    self->buffer = buffer;
    RETURN_ZVAL(&result, 1, 0);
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
    } catch (...) {
        delete buffer;
        convertCppException();
        RETURN_THROWS();
    }
    self->buffer = buffer;
    RETURN_ZVAL(&result, 1, 0);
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
        ortv::LetterboxGeo geo;
        geo.srcW = static_cast<int32_t>(optLong(options_z, "imageW", dopts.modelW));
    geo.srcH = static_cast<int32_t>(optLong(options_z, "imageH", dopts.modelH));
    geo.dstW = dopts.modelW;
    geo.dstH = dopts.modelH;
    geo.scale = static_cast<float>(optDouble(options_z, "scale", 1.0));
    geo.padX = static_cast<int32_t>(optLong(options_z, "padX", 0));
    geo.padY = static_cast<int32_t>(optLong(options_z, "padY", 0));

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

    if (ZSTR_LEN(bytes) % sizeof(float) != 0) {
        throwDecodeError("head byte size is not a whole number of float32");
        RETURN_THROWS();
    }
    const size_t floats = ZSTR_LEN(bytes) / sizeof(float);
    if (floats != static_cast<size_t>(steps) * static_cast<size_t>(classes)) {
        throwDecodeError("head byte size does not match shape");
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
    if (options_z != nullptr && Z_TYPE_P(options_z) == IS_ARRAY) {
        zval *blank = zend_hash_str_find(Z_ARRVAL_P(options_z), "blankIndex",
                                         sizeof("blankIndex") - 1);
        if (blank != nullptr) {
            ctc.blankIndex = static_cast<int32_t>(zval_get_long(blank));
        }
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

    if (ZSTR_LEN(bytes) % sizeof(float) != 0) {
        throwDecodeError("map byte size is not a whole number of float32");
        RETURN_THROWS();
    }
    const size_t floats = ZSTR_LEN(bytes) / sizeof(float);
    if (floats != static_cast<size_t>(height) * static_cast<size_t>(width)) {
        throwDecodeError("map byte size does not match shape");
        RETURN_THROWS();
    }

    ortv::DbDetectionOptions db;
    db.scoreThreshold = static_cast<float>(optDouble(options_z, "conf",
                                                    db.scoreThreshold));
    db.unclipRatio = static_cast<float>(optDouble(options_z, "unclipRatio",
                                                  db.unclipRatio));
    db.minSize = static_cast<int32_t>(optLong(options_z, "minSize", db.minSize));
    db.maxDetections =
        static_cast<int32_t>(optLong(options_z, "maxDet", db.maxDetections));

    ortv::LetterboxGeo geo;
    geo.srcW = static_cast<int32_t>(optLong(options_z, "imageW", width));
    geo.srcH = static_cast<int32_t>(optLong(options_z, "imageH", height));
    geo.dstW = static_cast<int32_t>(width);
    geo.dstH = static_cast<int32_t>(height);
    geo.scale = static_cast<float>(optDouble(options_z, "scale", 1.0));
    geo.padX = static_cast<int32_t>(optLong(options_z, "padX", 0));
    geo.padY = static_cast<int32_t>(optLong(options_z, "padY", 0));

    try {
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

PHP_METHOD(OnnxRuntime_Vision_Detection, x1) {
    RETURN_DOUBLE(detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->x1);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, y1) {
    RETURN_DOUBLE(detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->y1);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, x2) {
    RETURN_DOUBLE(detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->x2);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, y2) {
    RETURN_DOUBLE(detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->y2);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, score) {
    RETURN_DOUBLE(detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->score);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, classId) {
    RETURN_LONG(detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->classId);
}

PHP_METHOD(OnnxRuntime_Vision_Detection, className) {
    const auto &name = detectionObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->det->className;
    if (name.empty()) {
        RETURN_NULL();
    }
    RETURN_STRINGL(name.c_str(), static_cast<int>(name.size()));
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, imageWidth) {
    RETURN_LONG(resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->result->imageW);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, imageHeight) {
    RETURN_LONG(resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->result->imageH);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, modelWidth) {
    RETURN_LONG(resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->result->modelW);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, modelHeight) {
    RETURN_LONG(resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->result->modelH);
}

PHP_METHOD(OnnxRuntime_Vision_DetectionResult, detections) {
    appendDetections(return_value, *resultObjectFromZendObject(Z_OBJ_P(ZEND_THIS))->result);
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
    PHP_FE_END
};

ZEND_BEGIN_ARG_INFO(arginfo_detector_detect, 0)
ZEND_ARG_INFO(0, session)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_detector_letterbox, 0)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_detector_decode_head, 0)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_detector_resize, 0)
ZEND_ARG_INFO(0, image)
ZEND_ARG_INFO(0, width)
ZEND_ARG_INFO(0, height)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_ocr_decode_recognition, 0)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, charset)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO(arginfo_ocr_decode_db, 0)
ZEND_ARG_INFO(0, bytes)
ZEND_ARG_INFO(0, shape)
ZEND_ARG_INFO(0, options)
ZEND_END_ARG_INFO()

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

const zend_function_entry ocr_methods[] = {
    PHP_ME(OnnxRuntime_Vision_Ocr, decodeRecognitionHead,
           arginfo_ocr_decode_recognition,
           ZEND_ACC_PUBLIC | ZEND_ACC_STATIC)
    PHP_ME(OnnxRuntime_Vision_Ocr, decodeDbHead, arginfo_ocr_decode_db,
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
    image_ce = zend_register_internal_class_with_flags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Detector", detector_methods);
    zend_register_internal_class_with_flags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Detection", detection_methods);
    detection_ce = zend_register_internal_class_with_flags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "DetectionResult",
                        detection_result_methods);
    detection_result_ce = zend_register_internal_class_with_flags(
        &ce, nullptr, ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES);

    INIT_NS_CLASS_ENTRY(ce, "OnnxRuntime\\Vision", "Ocr", ocr_methods);
    ocr_ce = zend_register_internal_class_with_flags(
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
