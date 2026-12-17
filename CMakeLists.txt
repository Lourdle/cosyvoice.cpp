cmake_minimum_required(VERSION 3.28)
project(cosyvoice VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)

# ClangCL (clang-cl) uses the MSVC ABI, so CMake sets MSVC=TRUE even though
# the frontend is Clang and accepts GNU-style flags (-Wno-*, -m<isa>). Track
# GNU-style compilers separately so warning suppressions and SIMD tier flags
# are not skipped or mis-mapped for clang-cl.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(COSYVOICE_GNU_STYLE_COMPILER TRUE)
else()
    set(COSYVOICE_GNU_STYLE_COMPILER FALSE)
endif()

# Require 64-bit architecture — this project does not support 32-bit builds.
if(CMAKE_SIZEOF_VOID_P LESS 8)
    message(FATAL_ERROR "cosyvoice requires a 64-bit build environment. "
            "Please configure with a 64-bit compiler/toolchain.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build position independent code (PIC) by default.
# This is crucial for OBJECT libraries that will be linked into a SHARED library on Linux.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Ensure all binaries and libraries go to the same output directories for easier local testing
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

include(GNUInstallDirs)

if(UNIX AND NOT APPLE)
    # Keep both the build tree and the installed tree relocatable on Linux.
    # Executables live in <prefix>/bin while shared libraries live in <prefix>/lib.
    set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
    set(CMAKE_INSTALL_RPATH "$ORIGIN;$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

include(FetchContent)

# -----------------------------------------------------------------------------
# Options & Paths
# -----------------------------------------------------------------------------
option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(COSYVOICE_NO_AUDIO "Disable audio API" OFF)
set(COSYVOICE_AUDIO_BACKEND "MINIAUDIO" CACHE STRING "Audio backend: MINIAUDIO or FFMPEG")
set_property(CACHE COSYVOICE_AUDIO_BACKEND PROPERTY STRINGS MINIAUDIO FFMPEG)
option(COSYVOICE_NO_ICU "Disable ICU dependency" OFF)
option(COSYVOICE_NO_FRONTEND "Disable ONNX Runtime dependency" OFF)

set(GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ggml" CACHE PATH "Path to ggml source directory")
set(ICU_PREBUILT_DIR "${CMAKE_BINARY_DIR}/_deps/icu" CACHE PATH "Path to custom prebuilt ICU")
set(COSYVOICE_ICU_VERSION "79.1" CACHE STRING "ICU release to download when no prebuilt/system ICU is found (e.g. 79.1)")
set(ORT_PREBUILT_DIR "${CMAKE_BINARY_DIR}/_deps/onnxruntime" CACHE PATH "Path to custom prebuilt ONNX Runtime")
set(COSYVOICE_ORT_VERSION "" CACHE STRING "Pin the auto-downloaded ONNX Runtime version (e.g. 1.32.0); empty selects the highest release tag")
set(FFMPEG_PREBUILT_DIR "${CMAKE_BINARY_DIR}/_deps/ffmpeg" CACHE PATH "Path to custom prebuilt FFmpeg")

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
include(cmake/Dependencies.cmake)

# -----------------------------------------------------------------------------
# Internal Common Utilities
# -----------------------------------------------------------------------------
add_subdirectory(common)

# -----------------------------------------------------------------------------
# Compiler Flags
# -----------------------------------------------------------------------------
# clang-cl does not define _DEBUG for Debug builds; keep the macro available
# to the core library and tools (common is added above).
if(COSYVOICE_GNU_STYLE_COMPILER)
    add_compile_definitions("$<$<CONFIG:Debug>:_DEBUG>")
endif()

# -----------------------------------------------------------------------------
# Core Library: cosyvoice
# -----------------------------------------------------------------------------
add_subdirectory(src)

# -----------------------------------------------------------------------------
# Tools (Executables)
# -----------------------------------------------------------------------------
add_subdirectory(tools)

option(COSYVOICE_BUILD_TESTS "Build model-backed regression tests" OFF)
if(COSYVOICE_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# -----------------------------------------------------------------------------
# Post-Build & Installation Rules
# -----------------------------------------------------------------------------
include(cmake/Install.cmake)
