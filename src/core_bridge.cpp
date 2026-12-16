#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "core_bridge.h"

#include <cstring>
#include <dlfcn.h>

#include "zend_hash.h"
#include "zend_modules.h"

namespace ortv {

namespace {

constexpr const char *CORE_MODULE_NAME = "onnxruntime";
constexpr const char *CORE_ENTRY_SYMBOL = "php_ort_get_core_api_v1";

using core_entry_fn = const php_ort_core_api_v1 *(*) (void);

const php_ort_core_api_v1 *g_api = nullptr;
CoreTier g_tier = CoreTier::Unavailable;
bool g_valid = false;
bool g_resolved = false;

/* Tier 1: loaded module registry -> captured dlopen handle.  Tier 2: global
 * symbol lookup.  Tier 3: neither, degrade. */
void *resolveEntry() {
    zend_module_entry *core = static_cast<zend_module_entry *>(
        zend_hash_str_find_ptr(&module_registry, CORE_MODULE_NAME,
                               std::strlen(CORE_MODULE_NAME)));
    if (core != nullptr && core->handle != nullptr) {
        void *sym = dlsym(core->handle, CORE_ENTRY_SYMBOL);
        if (sym != nullptr) {
            g_tier = CoreTier::ModuleHandle;
            return sym;
        }
    }

    void *sym = dlsym(RTLD_DEFAULT, CORE_ENTRY_SYMBOL);
    if (sym != nullptr) {
        g_tier = CoreTier::GlobalDlsym;
        return sym;
    }

    g_tier = CoreTier::Unavailable;
    return nullptr;
}

bool validateApi(const php_ort_core_api_v1 *api) {
    if (api->struct_size != sizeof(php_ort_core_api_v1)) {
        return false;
    }
    if (api->abi_version != PHP_ORT_CORE_ABI_VERSION) {
        return false;
    }
    return api->session_from_zval != nullptr &&
           api->tensor_from_buffer != nullptr &&
           api->session_run != nullptr &&
           api->tensor_shape != nullptr &&
           api->tensor_dtype != nullptr &&
           api->tensor_bytes != nullptr &&
           api->tensor_release != nullptr &&
           api->outputs_release != nullptr &&
           api->err_release != nullptr;
}

void ensureResolved() {
    if (g_resolved) {
        return;
    }
    g_resolved = true;
    g_api = nullptr;
    g_valid = false;

    void *sym = resolveEntry();
    if (sym == nullptr) {
        return;
    }
    auto entry = reinterpret_cast<core_entry_fn>(sym);
    g_api = entry();
    if (g_api == nullptr) {
        g_tier = CoreTier::Unavailable;
        return;
    }
    g_valid = validateApi(g_api);
}

}  // namespace

const php_ort_core_api_v1 *coreApi() {
    ensureResolved();
    return g_valid ? g_api : nullptr;
}

CoreTier coreTier() {
    ensureResolved();
    return g_tier;
}

bool coreApiValid() {
    ensureResolved();
    return g_valid;
}

void coreResetCache() {
    g_resolved = false;
    g_api = nullptr;
    g_tier = CoreTier::Unavailable;
    g_valid = false;
}

CoreChainResult runOnBuffer(zval *sessionZ, const void *data, size_t dataSize,
                            const int64_t *shape, size_t rank,
                            const php_ort_tensor_options_v1 *options) {
    CoreChainResult res;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        res.error = "core API unavailable; onnxruntime core not resolvable";
        return res;
    }
    res.available = true;

    php_ort_session_t session = nullptr;
    php_ort_tensor_t input = nullptr;
    php_ort_tensor_t *outputs = nullptr;
    size_t outputCount = 0;
    char *err = nullptr;
    int rc = PHP_ORT_OK;
    bool allReadable = false;

    session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        err = nullptr;
    }
    if (session == nullptr) {
        goto chain_done;
    }
    res.sessionResolved = true;

    rc = api->tensor_from_buffer(data, dataSize, shape, rank, options,
                                 &input, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        err = nullptr;
    }
    if (rc != PHP_ORT_OK || input == nullptr) {
        goto chain_done;
    }
    res.inputBuilt = true;

    rc = api->session_run(session, &input, 1, &outputs, &outputCount, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        err = nullptr;
    }
    if (rc != PHP_ORT_OK) {
        goto chain_done;
    }
    res.runOk = true;

    res.outputs.reserve(outputCount);
    allReadable = true;
    for (size_t i = 0; i < outputCount; ++i) {
        char *oerr = nullptr;
        size_t outRank = 0;
        const int64_t *outShape =
            api->tensor_shape(outputs[i], &outRank, &oerr);
        int32_t dtype = api->tensor_dtype(outputs[i], &oerr);
        size_t byteCount = 0;
        const void *bytes = api->tensor_bytes(outputs[i], &byteCount, &oerr);
        if (oerr != nullptr) {
            res.error = oerr;
            api->err_release(oerr);
        }

        CoreOutput output;
        output.dtype = dtype;
        if (outShape != nullptr) {
            output.shape.assign(outShape, outShape + outRank);
        }
        if (bytes != nullptr && byteCount > 0) {
            output.bytes.assign(static_cast<const uint8_t *>(bytes),
                                static_cast<const uint8_t *>(bytes) + byteCount);
        } else {
            allReadable = false;
        }
        res.outputs.push_back(std::move(output));
    }
    res.bytesOk = allReadable;

chain_done:
    if (outputs != nullptr) {
        api->outputs_release(outputs, outputCount);
    }
    if (input != nullptr) {
        api->tensor_release(input);
    }
    res.released = true;
    return res;
}

}  // namespace ortv
