/*
 * Portability shim for resolving a sibling PHP extension's exported entry
 * symbol.  POSIX looks up the captured module handle with dlsym; on Windows
 * the same handle is an HMODULE and goes through GetProcAddress.  Windows has
 * no RTLD_DEFAULT-style global fallback, so the global lookup returns null.
 */

#ifndef PHP_ORT_VISION_DL_SYM_H
#define PHP_ORT_VISION_DL_SYM_H

#ifdef _WIN32
#include <windows.h>

namespace ortv {

inline void *resolveModuleSymbol(void *handle, const char *symbol) {
    if (handle == nullptr) return nullptr;
    return reinterpret_cast<void *>(
        GetProcAddress(reinterpret_cast<HMODULE>(handle), symbol));
}

inline void *resolveGlobalSymbol(const char *symbol) {
    /* No RTLD_DEFAULT on Windows; fall back to the process base module, which
     * covers symbols linked into the main executable (static linkage) in
     * addition to a per-module GetProcAddress in resolveModuleSymbol. */
    HMODULE process = GetModuleHandleA(nullptr);
    if (process == nullptr) return nullptr;
    return reinterpret_cast<void *>(GetProcAddress(process, symbol));
}

}  // namespace ortv

#else
#include <dlfcn.h>

namespace ortv {

inline void *resolveModuleSymbol(void *handle, const char *symbol) {
    return dlsym(handle, symbol);
}

inline void *resolveGlobalSymbol(const char *symbol) {
    return dlsym(RTLD_DEFAULT, symbol);
}

}  // namespace ortv

#endif

#endif  // PHP_ORT_VISION_DL_SYM_H
