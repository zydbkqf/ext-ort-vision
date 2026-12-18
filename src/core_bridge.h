/*
 * Bridge to the ext-onnxruntime core ABI.
 *
 * The vision extension never links against core or ORT.  It resolves the
 * versioned `php_ort_get_core_api_v1` entry at runtime through the same
 * three-tier search a satellite module uses, caches the immutable table for
 * the process, and degrades to a clear unavailable state when core is absent.
 *
 * Handles are opaque: nothing here dereferences a session / tensor pointer.
 * Allocation and freeing stay on the core side; output arrays and input
 * tensors built through the ABI are released back through the table.
 */

#ifndef PHP_ORT_VISION_CORE_BRIDGE_H
#define PHP_ORT_VISION_CORE_BRIDGE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "php.h"
#include "php_ort_core_api.h"

namespace ortv {

enum class CoreTier : int {
    Unavailable = 0,  /* core unresolved: degraded */
    ModuleHandle = 1, /* registry -> captured dlopen handle */
    GlobalDlsym = 2   /* RTLD_DEFAULT fallback */
};

/* One decoded output tensor, copied out of the borrowed ABI bytes pointer.
 * `valid` is true only when shape, dtype and bytes all read back successfully. */
struct CoreOutput {
    bool valid = false;
    int32_t dtype = PHP_ORT_TENSOR_UNDEFINED;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

/* Result of one ABI chain call; keeps the copied output payloads so the PHP
 * layer can hand them back without touching core handles after release. */
struct CoreChainResult {
    bool available = false;
    bool sessionResolved = false;
    bool inputBuilt = false;
    bool runOk = false;
    bool bytesOk = false;
    bool released = false;
    std::vector<CoreOutput> outputs;
    std::string error;
};

/* Lazily resolve and validate the core table; returns nullptr when degraded.
 * The returned pointer is immutable for the process lifetime. */
const php_ort_core_api_v1 *coreApi();

/* Resolution tier / validity flags for the probe entry point. */
CoreTier coreTier();
bool coreApiValid();

/* Human-readable reason the core table could not be resolved or validated;
 * empty when the ABI chain is available.  Distinguishes a missing extension,
 * a null entry, an ABI version mismatch, and a struct/field incompatibility. */
std::string coreBridgeError();

/* Drop the cached resolution so the next call re-runs the three-tier search.
 * Called from module shutdown; session/tensor handles are not cached here. */
void coreResetCache();

/* Metadata for one model input, copied out of the borrowed ABI view. */
struct CoreInputInfo {
    bool valid = false;
    int32_t dtype = PHP_ORT_TENSOR_UNDEFINED;
    std::vector<int64_t> shape;
    std::string error;
};

/*
 * Inspect one model input through the ABI: dtype and row-major shape.  When
 * the core build predates the metadata accessors the result is invalid with a
 * descriptive error; callers fall back to the default NCHW float contract.
 */
CoreInputInfo sessionInputInfo(zval *sessionZ, size_t index);

/*
 * Run the ABI chain against one owned input buffer:
 * session_from_zval -> tensor_from_buffer -> session_run -> read outputs,
 * then release the input handle and the whole output set.  The caller keeps
 * ownership of `data`; it is only borrowed for the tensor_from_buffer call.
 * Every handle / error string this call creates is released before return.
 */
CoreChainResult runOnBuffer(zval *sessionZ, const void *data, size_t dataSize,
                             const int64_t *shape, size_t rank,
                             const php_ort_tensor_options_v1 *options);

}  // namespace ortv

#endif  // PHP_ORT_VISION_CORE_BRIDGE_H
