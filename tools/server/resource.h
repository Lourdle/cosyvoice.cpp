#pragma once

/* Resource identifiers */
#define IDR_WEBUI_HTML  100
#define IDR_WEBUI_CSS   101
#define IDR_WEBUI_JS    102
#define IDR_WEBUI_LOGIN_HTML 103

#ifndef RC_INVOKED
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Load an embedded resource by integer ID.
 * Returns a read-only pointer to the resource data and sets out_size.
 * Returns NULL on failure.
 */
const void* server_resource_load(unsigned int id, size_t* out_size);

#ifdef __cplusplus
}
#endif
#endif /* RC_INVOKED */
