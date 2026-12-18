#include "imagick_adapter.h"

#include <cstring>

#include "zend_hash.h"
#include "zend_modules.h"
#include "zend_interfaces.h"

#include "decoder.h"
#include "vision_error.h"

namespace ortv {

namespace {

constexpr const char *IMAGICK_MODULE_NAME = "imagick";
constexpr const char *IMAGICK_CLASS_NAME = "Imagick";

bool imagickModuleLoaded() {
    zend_module_entry *module = static_cast<zend_module_entry *>(
        zend_hash_str_find_ptr(&module_registry, IMAGICK_MODULE_NAME,
                               std::strlen(IMAGICK_MODULE_NAME)));
    return module != nullptr;
}

/* Owns a temporarily returned PHP string until it is handed to the decoder
 * or dropped on failure. */
class BlobGuard {
public:
    BlobGuard() { ZVAL_UNDEF(&blob); }
    ~BlobGuard() { zval_ptr_dtor(&blob); }

    zval blob;
};

}  // namespace

bool imagickAdapterAvailable() {
    return imagickModuleLoaded();
}

void decodeFromImagick(zval *imagickObject, const DecodeLimits &limits,
                       ImageBuffer &out) {
    if (!imagickModuleLoaded()) {
        throw DecodeError("Imagick adapter unavailable: imagick extension is "
                          "not loaded");
    }
    if (Z_TYPE_P(imagickObject) != IS_OBJECT) {
        throw DecodeError("value is not an Imagick image");
    }
    zend_class_entry *ce = Z_OBJCE_P(imagickObject);
    if (ce->name == nullptr ||
        std::strcmp(ZSTR_VAL(ce->name), IMAGICK_CLASS_NAME) != 0) {
        throw DecodeError("value is not an Imagick image");
    }

    BlobGuard guard;
    zval *ret = zend_call_method_with_0_params(
        Z_OBJ_P(imagickObject), ce, nullptr, "getImageBlob", &guard.blob);

    if (EG(exception) != nullptr) {
        // Preserve a pending Imagick-raised PHP exception; do not mask it with
        // a generic decode failure.  The caller recognizes this sentinel and
        // leaves EG(exception) untouched rather than converting it.
        throw PendingPhpException();
    }

    if (ret == nullptr || Z_TYPE_P(&guard.blob) != IS_STRING) {
        throw DecodeError("Imagick object produced no encoded image blob");
    }

    std::string error;
    const uint8_t *bytes =
        reinterpret_cast<const uint8_t *>(Z_STR(guard.blob)->val);
    const size_t length = ZSTR_LEN(Z_STR(guard.blob));
    if (!decodeImage(bytes, length, limits, out, error)) {
        throw DecodeError(error.empty() ? "Imagick blob decode failed" : error);
    }
}

}  // namespace ortv
