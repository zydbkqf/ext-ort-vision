#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "core_bridge.h"

#include <cstddef>
#include <cstring>

#include "dl_sym.h"
#include "zend_hash.h"
#include "zend_modules.h"

namespace ortv {

namespace {

constexpr const char *CORE_MODULE_NAME = "onnxruntime";
constexpr const char *CORE_ENTRY_SYMBOL = "php_ort_get_core_api_v1";

using core_entry_fn = const php_ort_core_api_v1 *(*) (void);

/* Per-thread resolution cache: under ZTS each worker thread keeps its own copy
 * instead of sharing mutable bridge state across threads; under NTS thread_local
 * has no overhead.  A failed lookup is left unresolved so a later call retries. */
thread_local const php_ort_core_api_v1 *g_api = nullptr;
thread_local CoreTier g_tier = CoreTier::Unavailable;
thread_local bool g_valid = false;
thread_local bool g_resolved = false;
thread_local std::string g_invalidReason;

/* Tier 1: loaded module registry -> captured dlopen handle.  Tier 2: global
 * symbol lookup.  Tier 3: neither, degrade. */
void *resolveEntry() {
    zend_module_entry *core = static_cast<zend_module_entry *>(
        zend_hash_str_find_ptr(&module_registry, CORE_MODULE_NAME,
                               std::strlen(CORE_MODULE_NAME)));
    if (core != nullptr && core->handle != nullptr) {
        void *sym = resolveModuleSymbol(core->handle, CORE_ENTRY_SYMBOL);
        if (sym != nullptr) {
            g_tier = CoreTier::ModuleHandle;
            return sym;
        }
    }

    void *sym = resolveGlobalSymbol(CORE_ENTRY_SYMBOL);
    if (sym != nullptr) {
        g_tier = CoreTier::GlobalDlsym;
        return sym;
    }

    g_tier = CoreTier::Unavailable;
    return nullptr;
}

bool fieldCovered(const php_ort_core_api_v1 *api, size_t offset, size_t width) {
    return api->struct_size >= static_cast<uint32_t>(offset + width);
}

bool validateApi(const php_ort_core_api_v1 *api, std::string &reason) {
    if (api->abi_version != PHP_ORT_CORE_ABI_VERSION) {
        reason = "core ABI version mismatch: extension expects ABI " +
                 std::to_string(PHP_ORT_CORE_ABI_VERSION) + ", core reports " +
                 std::to_string(api->abi_version);
        return false;
    }
    /* The last field this extension calls in declaration order.  The core must
     * cover at least through it; a newer core that appends optional pointers
     * after this grows `struct_size` further and still passes.  An older core
     * that lacks a required field has a smaller struct_size and is rejected. */
    const size_t requiredTail =
        offsetof(php_ort_core_api_v1, session_run) + sizeof(api->session_run);
    if (api->struct_size < requiredTail) {
        reason = "core ABI struct is too small: core build predates required fields";
        return false;
    }
    auto required = [&](const char *name, size_t offset,
                        auto fn) -> bool {
        if (!fieldCovered(api, offset, sizeof(fn)) || fn == nullptr) {
            reason = std::string("core ABI table missing required field: ") + name;
            return false;
        }
        return true;
    };
    return required("session_from_zval",
                     offsetof(php_ort_core_api_v1, session_from_zval),
                     api->session_from_zval) &&
           required("tensor_shape", offsetof(php_ort_core_api_v1, tensor_shape),
                    api->tensor_shape) &&
           required("tensor_dtype", offsetof(php_ort_core_api_v1, tensor_dtype),
                    api->tensor_dtype) &&
           required("tensor_bytes", offsetof(php_ort_core_api_v1, tensor_bytes),
                    api->tensor_bytes) &&
           required("tensor_release", offsetof(php_ort_core_api_v1, tensor_release),
                    api->tensor_release) &&
           required("outputs_release",
                    offsetof(php_ort_core_api_v1, outputs_release),
                    api->outputs_release) &&
           required("err_release", offsetof(php_ort_core_api_v1, err_release),
                    api->err_release) &&
           required("tensor_from_buffer",
                    offsetof(php_ort_core_api_v1, tensor_from_buffer),
                    api->tensor_from_buffer) &&
           required("session_run", offsetof(php_ort_core_api_v1, session_run),
                    api->session_run);
}

/* Read one output through the three accessors, each with its own error
 * variable.  The output is marked valid only when shape, dtype and bytes all
 * read back; any failure leaves it invalid and records the first error. */
bool readCoreOutput(const php_ort_core_api_v1 *api, php_ort_tensor_t tensor,
                    CoreOutput &out, std::string &error) {
    char *shapeErr = nullptr;
    size_t rank = 0;
    const int64_t *shape = api->tensor_shape(tensor, &rank, &shapeErr);
    if (shapeErr != nullptr) {
        error = shapeErr;
        api->err_release(shapeErr);
        return false;
    }
    if (shape == nullptr || rank == 0) {
        error = "output tensor shape unavailable";
        return false;
    }

    char *dtypeErr = nullptr;
    const int32_t dtype = api->tensor_dtype(tensor, &dtypeErr);
    if (dtypeErr != nullptr) {
        error = dtypeErr;
        api->err_release(dtypeErr);
        return false;
    }

    char *bytesErr = nullptr;
    size_t byteCount = 0;
    const void *bytes = api->tensor_bytes(tensor, &byteCount, &bytesErr);
    if (bytesErr != nullptr) {
        error = bytesErr;
        api->err_release(bytesErr);
        return false;
    }
    if (bytes == nullptr) {
        error = "output tensor bytes unavailable";
        return false;
    }

    out.dtype = dtype;
    out.shape.assign(shape, shape + rank);
    out.bytes.assign(static_cast<const uint8_t *>(bytes),
                     static_cast<const uint8_t *>(bytes) + byteCount);
    out.valid = true;
    return true;
}

void ensureResolved() {
    /* A successful, valid resolution is cached for the process lifetime.  A
     * failure is not cached: leave the state unresolved so a later call retries
     * the lookup instead of sticking with an unrecoverable unavailable state. */
    if (g_resolved && g_valid) {
        return;
    }
    g_api = nullptr;
    g_valid = false;
    g_tier = CoreTier::Unavailable;
    g_invalidReason.clear();

    void *sym = resolveEntry();
    if (sym == nullptr) {
        g_invalidReason = "onnxruntime core extension is not loaded or resolvable";
        g_resolved = false;
        return;
    }
    auto entry = reinterpret_cast<core_entry_fn>(sym);
    g_api = entry();
    if (g_api == nullptr) {
        g_invalidReason = "core entry returned a null API table";
        g_resolved = false;
        return;
    }
    g_valid = validateApi(g_api, g_invalidReason);
    g_resolved = g_valid;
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

std::string coreBridgeError() {
    ensureResolved();
    return g_invalidReason;
}

void coreResetCache() {
    g_resolved = false;
    g_api = nullptr;
    g_tier = CoreTier::Unavailable;
    g_valid = false;
    g_invalidReason.clear();
}

CoreChainResult runOnBuffer(zval *sessionZ, const void *data, size_t dataSize,
                            const int64_t *shape, size_t rank,
                            const php_ort_tensor_options_v1 *options) {
    CoreChainResult res;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        res.error = g_invalidReason.empty()
                        ? "core API unavailable; onnxruntime core not resolvable"
                        : g_invalidReason;
        return res;
    }
    res.available = true;

    php_ort_session_t session = nullptr;
    php_ort_tensor_t input = nullptr;
    php_ort_tensor_t *outputs = nullptr;
    size_t outputCount = 0;
    char *err = nullptr;
    int rc = PHP_ORT_OK;

    session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        err = nullptr;
    }
    if (session != nullptr) {
        res.sessionResolved = true;

        rc = api->tensor_from_buffer(data, dataSize, shape, rank, options,
                                     &input, &err);
        if (err != nullptr) {
            res.error = err;
            api->err_release(err);
            err = nullptr;
        }
        if (rc == PHP_ORT_OK && input != nullptr) {
            res.inputBuilt = true;

            rc = api->session_run(session, &input, 1, &outputs, &outputCount,
                                  &err);
            if (err != nullptr) {
                res.error = err;
                api->err_release(err);
                err = nullptr;
            }
            if (rc == PHP_ORT_OK) {
                res.runOk = true;

                res.outputs.reserve(outputCount);
                bool allReadable = true;
                for (size_t i = 0; i < outputCount; ++i) {
                    CoreOutput output;
                    std::string outErr;
                    if (!readCoreOutput(api, outputs[i], output, outErr)) {
                        allReadable = false;
                        if (res.error.empty() && !outErr.empty()) {
                            res.error = outErr;
                        }
                    }
                    res.outputs.push_back(std::move(output));
                }
                res.bytesOk = allReadable && outputCount > 0;
            }
        }
    }

    if (outputs != nullptr) {
        api->outputs_release(outputs, outputCount);
    }
    if (input != nullptr) {
        api->tensor_release(input);
    }
    res.released = true;
    return res;
}

CoreInputInfo sessionInputInfo(zval *sessionZ, size_t index) {
    CoreInputInfo res;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        res.error = g_invalidReason.empty()
                        ? "core API unavailable; onnxruntime core not resolvable"
                        : g_invalidReason;
        return res;
    }
    if (!fieldCovered(api, offsetof(php_ort_core_api_v1, input_count),
                      sizeof(api->input_count)) ||
        api->input_count == nullptr ||
        !fieldCovered(api, offsetof(php_ort_core_api_v1, input_dtype),
                      sizeof(api->input_dtype)) ||
        api->input_dtype == nullptr ||
        !fieldCovered(api, offsetof(php_ort_core_api_v1, input_shape),
                      sizeof(api->input_shape)) ||
        api->input_shape == nullptr) {
        res.error = "core does not expose input metadata";
        return res;
    }

    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (session == nullptr) {
        res.error = "session unresolvable";
        return res;
    }

    size_t count = api->input_count(session, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (index >= count) {
        res.error = "input index out of range";
        return res;
    }

    int32_t dtype = api->input_dtype(session, index, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }

    size_t rank = 0;
    const int64_t *shape = api->input_shape(session, index, &rank, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (shape == nullptr || rank == 0) {
        res.error = "input tensor shape unavailable";
        return res;
    }

    res.dtype = dtype;
    res.shape.assign(shape, shape + rank);
    res.valid = true;
    return res;
}

}  // namespace ortv
