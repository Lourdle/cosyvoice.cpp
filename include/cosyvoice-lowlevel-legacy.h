#ifndef COSYVOICE_LOWLEVEL_LEGACY_H
#define COSYVOICE_LOWLEVEL_LEGACY_H

#include "cosyvoice.h"
#include "cosyvoice-lowlevel.h"
#include "cosyvoice-legacy.h"

#ifdef __cplusplus
extern "C" {
#endif

// ----------------------------------------------------------------------------
// Context Parameters Versioning
// ----------------------------------------------------------------------------

#define COSYVOICE_CONTEXT_PARAMS_VERSION     (0ul)
#define COSYVOICE_CONTEXT_PARAMS_V2_VERSION  (1ul)
#define COSYVOICE_CONTEXT_PARAMS_V3_VERSION  (2ul)
#define COSYVOICE_CONTEXT_PARAMS_V4_VERSION  (3ul)

// ----------------------------------------------------------------------------
// Legacy Context Loading
// ----------------------------------------------------------------------------

/**
 * @brief Load a model context with explicit backend, threading, and legacy context parameters.
 * @note Initializes the runtime automatically when needed.
 * @note `backend == NULL` selects the default backend.
 * @note If `backend != NULL`, ownership is transferred to the library: on success `cosyvoice_free()`
 *       releases it, on failure the loader frees it before returning `NULL`.
 * @note Set `n_threads` to 0 to use hardware concurrency when available.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_from_file_ext(
    const char*                       filename,
    const cosyvoice_context_params_t* params,
    ggml_backend_t                    backend,
    uint32_t                          n_threads,
    uint32_t                          params_version
);

#ifdef __cplusplus
}

namespace cosyvoice::internal_utils
{
template<typename T, typename U>
struct _is_same { static constexpr bool value = false; };
template<typename T>
struct _is_same<T, T> { static constexpr bool value = true; };
}

/**
 * @brief C++ wrapper for `cosyvoice_load_from_file_ext` that deduces the legacy context parameter version from the type of `params`.
 * @note This overload is only available in C++ and requires the full definition of all context parameter types.
 */
template<typename params_t>
constexpr cosyvoice_context_t cosyvoice_load_from_file_ext(
    const char*                       filename,
    const params_t*                   params,
    ggml_backend_t                    backend,
    uint32_t                          n_threads
)
{
    using namespace cosyvoice::internal_utils;

    if constexpr (_is_same<params_t, cosyvoice_context_params_t>::value)
        return cosyvoice_load_from_file_ext(filename, params, backend, n_threads, COSYVOICE_CONTEXT_PARAMS_VERSION);
    else if constexpr (_is_same<params_t, cosyvoice_context_params_v2_t>::value)
        return cosyvoice_load_from_file_ext(filename, &params->base_params, backend, n_threads, COSYVOICE_CONTEXT_PARAMS_V2_VERSION);
    else if constexpr (_is_same<params_t, cosyvoice_context_params_v3_t>::value)
        return cosyvoice_load_from_file_ext(filename, &params->base_params.base_params, backend, n_threads, COSYVOICE_CONTEXT_PARAMS_V3_VERSION);
    else if constexpr (_is_same<params_t, cosyvoice_context_params_v4_t>::value)
        return cosyvoice_load_from_file_ext(filename, &params->base_params.base_params.base_params, backend, n_threads, COSYVOICE_CONTEXT_PARAMS_V4_VERSION);
    else
    {
        static_assert(_is_same<params_t, cosyvoice_context_params_v2_cpp>::value || _is_same<params_t, cosyvoice_context_params_v3_cpp>::value || _is_same<params_t, cosyvoice_context_params_v4_cpp>::value, "Unsupported context parameter type");
        constexpr auto version =
            _is_same<params_t, cosyvoice_context_params_v4_cpp>::value ? COSYVOICE_CONTEXT_PARAMS_V4_VERSION :
            _is_same<params_t, cosyvoice_context_params_v3_cpp>::value ? COSYVOICE_CONTEXT_PARAMS_V3_VERSION :
            COSYVOICE_CONTEXT_PARAMS_V2_VERSION;
        return cosyvoice_load_from_file_ext(filename, reinterpret_cast<const cosyvoice_context_params_t*>(params), backend, n_threads, version);
    }
}

extern "C" {
#endif

/**
 * @brief Load a model context from memory with explicit backend, threading, and legacy context parameters.
 * @note Initializes the runtime automatically when needed.
 * @note `backend == NULL` selects the default backend.
 * @note If `backend != NULL`, ownership is transferred to the library: on success `cosyvoice_free()`
 *       releases it, on failure the loader frees it before returning `NULL`.
 * @note Set `n_threads` to 0 to use hardware concurrency when available.
 * @note After loading, the data buffer is no longer needed and can be freed by the caller.
 */
COSYVOICE_API cosyvoice_context_t cosyvoice_load_ext(
    const void*                       data,
    size_t                            size,
    const cosyvoice_context_params_t* params,
    ggml_backend_t                    backend,
    uint32_t                          n_threads,
    uint32_t                          params_version
);

#ifdef __cplusplus
}
#endif

#endif // COSYVOICE_LOWLEVEL_LEGACY_H
