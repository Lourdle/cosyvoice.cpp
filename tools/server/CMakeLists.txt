set(SERVER_SOURCES
    cosyvoice-server.h
    cosyvoice-server.cpp
)

set(SERVER_EXTRA_SOURCES
    server_common.h
    cosyvoice-server-backend.cpp
    server_common.cpp
)

set(SERVER_MODULE_INTERFACES
    nlohmann-json.ixx
    httplib.ixx
)

set(SERVER_COMMON_INCLUDES
    "${CMAKE_SOURCE_DIR}/vendor"
    "${CMAKE_SOURCE_DIR}/vendor/cpp-httplib"
)
set(SERVER_COMMON_LIBS cosyvoice common ggml tools_common)

option(COSYVOICE_SERVER_NO_WEBUI
    "Disable embedded WebUI in cosyvoice-server (removes C23 #embed dependency)" OFF)

option(COSYVOICE_USE_PCH
    "Force use of precompiled headers instead of C++20 modules" OFF)

set(COSYVOICE_SERVER_DEFAULT_MODE "WEBUI" CACHE STRING
    "Default server mode when neither --api nor --webui is given (WEBUI or API)")

if(NOT COSYVOICE_SERVER_DEFAULT_MODE STREQUAL "WEBUI" AND
   NOT COSYVOICE_SERVER_DEFAULT_MODE STREQUAL "API")
    message(FATAL_ERROR "COSYVOICE_SERVER_DEFAULT_MODE must be WEBUI or API (got: ${COSYVOICE_SERVER_DEFAULT_MODE})")
endif()

if(NOT COSYVOICE_SERVER_NO_WEBUI)
    list(APPEND SERVER_EXTRA_SOURCES
        cosyvoice-server-webui.cpp
    )

    # Embedded resources: Windows uses RC, others use C23 #embed
    if(WIN32)
        list(APPEND SERVER_SOURCES
            resource.h
            resource_win.c
            cosyvoice-server.rc
        )
    else()
        set(CMAKE_C_STANDARD 23)
        list(APPEND SERVER_SOURCES
            resource.h
            resource_embed.c
        )
    endif()
endif()

# C++20 module dependency scanning is only supported with specific generator
# and compiler combinations. If unsupported, fall back to precompiled headers.
set(_use_modules TRUE)
set(_fallback_reason "")

# COSYVOICE_USE_PCH forces the precompiled-header path regardless of module support
if(COSYVOICE_USE_PCH)
    set(_use_modules FALSE)
    set(_fallback_reason "COSYVOICE_USE_PCH is enabled")
endif()

# Makefile-based generators do not support module scanning
if(_use_modules AND CMAKE_GENERATOR MATCHES "Makefiles$|^NMake")
    set(_use_modules FALSE)
    set(_fallback_reason "${CMAKE_GENERATOR} does not support module scanning")
endif()

# Ninja requires version 1.11+ for module scanning
if(_use_modules AND CMAKE_GENERATOR MATCHES "Ninja")
    execute_process(COMMAND "${CMAKE_MAKE_PROGRAM}" --version
        OUTPUT_VARIABLE _ninja_version
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(_ninja_version VERSION_LESS "1.11")
        set(_use_modules FALSE)
        set(_fallback_reason "Ninja ${_ninja_version} does not support module scanning (requires 1.11+)")
    endif()
endif()

# Compiler must support module dependency scanning
if(_use_modules)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "14.0")
            set(_use_modules FALSE)
            set(_fallback_reason "GCC ${CMAKE_CXX_COMPILER_VERSION} does not support module scanning (requires 14+)")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "16.0")
            set(_use_modules FALSE)
            set(_fallback_reason "Clang ${CMAKE_CXX_COMPILER_VERSION} does not support module scanning (requires 16+)")
        elseif(MSVC OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            # clang-cl reports CMAKE_CXX_COMPILER_ID=Clang, but CMake has no
            # module dependency scanner for its MSVC frontend variant.
            set(_use_modules FALSE)
            set(_fallback_reason "ClangCL (clang-cl) does not support C++20 module scanning")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "14.34")
            set(_use_modules FALSE)
            set(_fallback_reason "MSVC ${CMAKE_CXX_COMPILER_VERSION} does not support module scanning (requires 14.34+)")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
        set(_use_modules FALSE)
        set(_fallback_reason "AppleClang does not support module scanning")
    else()
        set(_use_modules FALSE)
        set(_fallback_reason "Unknown compiler ${CMAKE_CXX_COMPILER_ID} — module scanning not verified")
    endif()
endif()

if(COSYVOICE_SERVER_NO_WEBUI)
    set_property(SOURCE cosyvoice-server.cpp APPEND PROPERTY COMPILE_DEFINITIONS "COSYVOICE_SERVER_NO_WEBUI")
endif()
if(COSYVOICE_SERVER_DEFAULT_MODE STREQUAL "API")
    set_property(SOURCE cosyvoice-server.cpp APPEND PROPERTY COMPILE_DEFINITIONS "COSYVOICE_SERVER_DEFAULT_MODE_API")
endif()

if(COSYVOICE_NO_AUDIO)
    set_property(SOURCE cosyvoice-server.cpp cosyvoice-server-webui.cpp cosyvoice-server-backend.cpp server_common.cpp APPEND PROPERTY COMPILE_DEFINITIONS "COSYVOICE_NO_AUDIO")
elseif(COSYVOICE_AUDIO_BACKEND STREQUAL "FFMPEG")
    set_property(SOURCE server_common.cpp APPEND PROPERTY COMPILE_DEFINITIONS "COSYVOICE_AUDIO_BACKEND_FFMPEG")
endif()

if(COSYVOICE_NO_FRONTEND)
    set_property(SOURCE cosyvoice-server-webui.cpp cosyvoice-server.cpp cosyvoice-server-backend.cpp server_common.cpp APPEND PROPERTY COMPILE_DEFINITIONS "COSYVOICE_NO_FRONTEND")
endif()
if(COSYVOICE_NO_ICU)
    set_property(SOURCE cosyvoice-server.cpp cosyvoice-server-webui.cpp APPEND PROPERTY COMPILE_DEFINITIONS "COSYVOICE_NO_ICU")
endif()

if(NOT _use_modules)
    message(WARNING "${_fallback_reason}. "
                    "Falling back to precompiled headers for cosyvoice-server. "
                    "Use a supported compiler/generator for module support.")

    # PCH object library (only for selected translation units that need httplib/nlohmann)
    add_library(cosyvoice-server-provider STATIC
        pch.h
        ${SERVER_EXTRA_SOURCES}
    )
    target_precompile_headers(cosyvoice-server-provider PRIVATE pch.h)
    target_include_directories(cosyvoice-server-provider PRIVATE ${SERVER_COMMON_INCLUDES})
    target_link_libraries(cosyvoice-server-provider PRIVATE ${SERVER_COMMON_LIBS})
    target_compile_definitions(cosyvoice-server-provider PRIVATE COSYVOICE_USE_PCH)
    target_link_libraries(cosyvoice-server-provider PRIVATE ggml-base)

    # Main executable (no PCH; objects from cosyvoice-server-provider link in automatically)
    add_executable(cosyvoice-server ${SERVER_SOURCES})
    target_link_libraries(cosyvoice-server PRIVATE cosyvoice-server-provider ${SERVER_COMMON_LIBS})
else()
    # C++20 modules (Ninja, Visual Studio, Xcode, etc.)
    add_executable(cosyvoice-server ${SERVER_SOURCES} ${SERVER_EXTRA_SOURCES})
    target_sources(cosyvoice-server PRIVATE
        FILE_SET CXX_MODULES
        FILES ${SERVER_MODULE_INTERFACES}
    )

    target_link_libraries(cosyvoice-server PRIVATE ${SERVER_COMMON_LIBS})
endif()

target_include_directories(cosyvoice-server PRIVATE ${SERVER_COMMON_INCLUDES})
target_link_libraries(cosyvoice-server PRIVATE ggml-base)

install(TARGETS cosyvoice-server
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
