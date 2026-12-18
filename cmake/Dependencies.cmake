# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------

# 1. PCRE2
# We force PCRE2 to be built as a static library regardless of the global BUILD_SHARED_LIBS
set(ORIGINAL_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build static PCRE2" FORCE)
set(PCRE2_BUILD_PCRE2_8 ON CACHE BOOL "Build 8-bit PCRE2" FORCE)
set(PCRE2_BUILD_PCRE2_16 ON CACHE BOOL "Build 16-bit PCRE2" FORCE)
set(PCRE2_BUILD_TESTS OFF CACHE BOOL "Disable PCRE2 tests" FORCE)
set(PCRE2_BUILD_GREP OFF CACHE BOOL "Disable PCRE2 grep" FORCE)
set(PCRE2_BUILD_PCRE2GREP OFF CACHE BOOL "Disable pcre2grep executable" FORCE)
add_subdirectory(vendor/pcre2)
# Restore the global BUILD_SHARED_LIBS setting for subsequent targets (like ggml and cosyvoice)
set(BUILD_SHARED_LIBS ${ORIGINAL_BUILD_SHARED_LIBS} CACHE BOOL "Build shared libraries" FORCE)

# 2. GGML
#
# ggml is shallow-cloned at latest master on every platform — no pinned commit
# and no local patches.
#
# A local patch (cmake/patches/ggml-metal-pad-beg.patch, since removed) used to
# be applied here for Metal builds, because upstream's GGML_OP_PAD Metal kernel
# ignored the beg (left) paddings and rejects them in supports_op. That is fixed
# upstream in 46fc5b3bd6d3e4d2200194e4f5ad7a0e50078341 ("metal: support left and
# circular padding in GGML_OP_PAD"), synced from llama.cpp#29561
# (4364bf7232e65c34eca8d9500c5464389662de6b in ggml-org/llama.cpp), so nothing is
# patched here any more and Metal needs no special handling.
#
# On Apple (Metal) this also constrains a *prebuilt* ggml, e.g. the libggml
# dylibs shipped in a llama.cpp release: it must be built from a tree that
# includes that commit. An older Metal ggml reports GGML_OP_PAD as unsupported
# once any beg padding is non-zero, and the PAD nodes in the flow / LLM graphs
# then abort the graph compute — there is no silent CPU fallback for every graph
# that contains a PAD. CPU / CUDA / Vulkan were already aligned with the
# beg-padding semantics upstream, so no version floor applies elsewhere.
if(NOT EXISTS "${GGML_SOURCE_DIR}/CMakeLists.txt")
    message(STATUS "ggml not found in ${GGML_SOURCE_DIR}. Cloning from https://github.com/ggml-org/ggml.git...")
    execute_process(
        COMMAND git clone --depth=1 https://github.com/ggml-org/ggml.git "${GGML_SOURCE_DIR}"
        RESULT_VARIABLE GGML_CLONE_RESULT
    )
    if(NOT GGML_CLONE_RESULT EQUAL 0)
        message(FATAL_ERROR "Failed to clone ggml into ${GGML_SOURCE_DIR}")
    endif()
elseif(APPLE AND EXISTS "${GGML_SOURCE_DIR}/.git")
    # An existing checkout that predates the upstream Metal PAD fix still has a
    # PAD kernel that ignores beg paddings. Warn (do not fail) so a stale
    # vendor/ggml gets noticed instead of surfacing as a runtime abort. Metal
    # only: the beg-padding semantics this checks are the ones that Metal still
    # lacked, and the suggested rm -rf below is a POSIX command.
    # `lp0` is the beg-padding argument the upstream fix added to
    # ggml_metal_kargs_pad, and it appears nowhere else in that header.
    set(_GGML_METAL_IMPL_H "${GGML_SOURCE_DIR}/src/ggml-metal/ggml-metal-impl.h")
    if(EXISTS "${_GGML_METAL_IMPL_H}")
        file(READ "${_GGML_METAL_IMPL_H}" _GGML_METAL_IMPL_H_CONTENT)
        string(FIND "${_GGML_METAL_IMPL_H_CONTENT}" "lp0" _GGML_HAS_PAD_BEG)
        if(_GGML_HAS_PAD_BEG EQUAL -1)
            message(WARNING
                "vendor/ggml predates the upstream Metal PAD beg-padding fix "
                "(ggml 46fc5b3bd6d3e4d2200194e4f5ad7a0e50078341, from "
                "llama.cpp#29561): its Metal GGML_OP_PAD kernel ignores beg "
                "paddings, which Metal builds need. Run:\n"
                "  rm -rf ${GGML_SOURCE_DIR}")
        endif()
    endif()
endif()

# ggml is third-party code. Newer Clang versions enable extra diagnostics under
# ggml's own -Wpedantic that fire on ggml-common.h; suppress only those known
# warnings for ggml targets, after ggml's own flags, without changing flags for
# project targets.
set(_ggml_warning_suppressions "")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    include(CheckCXXCompilerFlag)
    set(_saved_cmake_required_flags "${CMAKE_REQUIRED_FLAGS}")
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -Werror=unknown-warning-option")
    foreach(_flag IN ITEMS -Wno-keyword-macro -Wno-gnu-anonymous-struct -Wno-nested-anon-types)
        string(MAKE_C_IDENTIFIER "COSYVOICE_HAS${_flag}" _flag_var)
        check_cxx_compiler_flag("${_flag}" ${_flag_var})
        if(${_flag_var})
            list(APPEND _ggml_warning_suppressions "${_flag}")
        endif()
    endforeach()
    set(CMAKE_REQUIRED_FLAGS "${_saved_cmake_required_flags}")
endif()

add_subdirectory("${GGML_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/_deps/ggml-build")

if(_ggml_warning_suppressions)
    function(_cosyvoice_suppress_ggml_warnings dir)
        get_directory_property(_targets DIRECTORY "${dir}" BUILDSYSTEM_TARGETS)
        foreach(_target IN LISTS _targets)
            get_target_property(_target_type "${_target}" TYPE)
            if(NOT _target_type STREQUAL "INTERFACE_LIBRARY")
                target_compile_options("${_target}" PRIVATE ${_ggml_warning_suppressions})
            endif()
        endforeach()
        get_directory_property(_subdirs DIRECTORY "${dir}" SUBDIRECTORIES)
        foreach(_subdir IN LISTS _subdirs)
            _cosyvoice_suppress_ggml_warnings("${_subdir}")
        endforeach()
    endfunction()
    _cosyvoice_suppress_ggml_warnings("${CMAKE_BINARY_DIR}/_deps/ggml-build")
endif()
unset(_ggml_warning_suppressions)

function(cosyvoice_fetch_github_latest_tag REPO OUT_TAG)
  string(REPLACE "/" "_" _repo_id "${REPO}")
  set(_latest_json "${CMAKE_BINARY_DIR}/_deps/${_repo_id}_latest.json")
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")

  file(DOWNLOAD
    "https://api.github.com/repos/${REPO}/releases/latest"
    "${_latest_json}"
    STATUS _download_status
    TLS_VERIFY ON
    HTTPHEADER "Accept: application/vnd.github+json"
    HTTPHEADER "User-Agent: cosyvoice-cmake"
  )

  list(GET _download_status 0 _download_code)
  if(NOT _download_code EQUAL 0)
    set(${OUT_TAG} "" PARENT_SCOPE)
    return()
  endif()

  file(READ "${_latest_json}" _latest_json_content)
  string(REGEX MATCH "\"tag_name\"[ \t\r\n]*:[ \t\r\n]*\"([^\"]+)\"" _tag_match "${_latest_json_content}")
  if(NOT CMAKE_MATCH_1)
    set(${OUT_TAG} "" PARENT_SCOPE)
    return()
  endif()

  set(${OUT_TAG} "${CMAKE_MATCH_1}" PARENT_SCOPE)
endfunction()

# Highest released version tag of a repository (e.g. v1.32.0).
#
# /releases/latest reports a single tag that GitHub marks "latest"; it can be
# a release with a non-version tag (e.g. microsoft/onnxruntime publishes
# plugin-ep-cuda/v0.4.0) and gives no way to see newer version tags. Query the
# tag list instead and compare vX.Y.Z numerically.
function(cosyvoice_fetch_github_max_semver_tag REPO OUT_TAG)
  string(REPLACE "/" "_" _repo_id "${REPO}")
  set(_tags_json "${CMAKE_BINARY_DIR}/_deps/${_repo_id}_tags.json")
  file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")

  # Authenticate when a token is available: unauthenticated API calls from
  # shared CI runner IPs are easily rate limited (HTTP 403). HTTPHEADER takes
  # one keyword per header.
  set(_http_headers
    "HTTPHEADER" "Accept: application/vnd.github+json"
    "HTTPHEADER" "User-Agent: cosyvoice-cmake"
  )
  if(DEFINED ENV{GITHUB_TOKEN} AND NOT "$ENV{GITHUB_TOKEN}" STREQUAL "")
    list(APPEND _http_headers "HTTPHEADER" "Authorization: Bearer $ENV{GITHUB_TOKEN}")
  endif()

  set(_download_code 1)
  foreach(_attempt RANGE 1 3)
    file(DOWNLOAD
      "https://api.github.com/repos/${REPO}/tags?per_page=100"
      "${_tags_json}"
      STATUS _download_status
      TIMEOUT 60
      TLS_VERIFY ON
      ${_http_headers}
    )
    list(GET _download_status 0 _download_code)
    if(_download_code EQUAL 0)
      break()
    endif()
    if(NOT _attempt EQUAL 3)
      execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 2)
    endif()
  endforeach()

  if(NOT _download_code EQUAL 0)
    message(STATUS "Failed to query GitHub tags for ${REPO}: ${_download_status}")
    set(${OUT_TAG} "" PARENT_SCOPE)
    return()
  endif()

  file(READ "${_tags_json}" _tags_json_content)
  string(REGEX MATCHALL
    "\"name\"[ \t\r\n]*:[ \t\r\n]*\"v[0-9]+\\.[0-9]+\\.[0-9]+\""
    _tag_entries "${_tags_json_content}")

  set(_best_tag "")
  set(_best_major -1)
  set(_best_minor -1)
  set(_best_patch -1)
  foreach(_entry IN LISTS _tag_entries)
    string(REGEX MATCH "v([0-9]+)\\.([0-9]+)\\.([0-9]+)" _tag_match "${_entry}")
    set(_major "${CMAKE_MATCH_1}")
    set(_minor "${CMAKE_MATCH_2}")
    set(_patch "${CMAKE_MATCH_3}")
    if(_major GREATER _best_major
        OR (_major EQUAL _best_major AND _minor GREATER _best_minor)
        OR (_major EQUAL _best_major AND _minor EQUAL _best_minor AND _patch GREATER _best_patch))
      set(_best_major "${_major}")
      set(_best_minor "${_minor}")
      set(_best_patch "${_patch}")
      set(_best_tag "v${_major}.${_minor}.${_patch}")
    endif()
  endforeach()

  set(${OUT_TAG} "${_best_tag}" PARENT_SCOPE)
endfunction()

# The upstream Linux downloads (ICU's Ubuntu 24.04 tarball, BtbN's
# linux64/linuxarm64 FFmpeg) are glibc binaries. musl, uClibc and bionic also
# report CMAKE_SYSTEM_NAME=Linux (Android itself is detected separately), so the
# download branches must check the libc instead of the system name.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckCSourceCompiles)
  check_c_source_compiles("
    #include <stdlib.h>
    #ifndef __GLIBC__
    #error not glibc
    #endif
    int main(void) { return 0; }" COSYVOICE_LIBC_IS_GLIBC)
  # The ICU Linux tarball is built on Ubuntu 24.04, so its glibc floor is 2.39
  # even though BtbN's FFmpeg builds target an older one.
  check_c_source_compiles("
    #include <stdlib.h>
    #if !defined(__GLIBC__) || __GLIBC__ < 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ < 39)
    #error glibc older than 2.39
    #endif
    int main(void) { return 0; }" COSYVOICE_LIBC_GLIBC_GE_239)

  if(NOT COSYVOICE_LIBC_IS_GLIBC)
    message(STATUS "Linux libc: non-glibc (upstream binary downloads disabled)")
  elseif(NOT COSYVOICE_LIBC_GLIBC_GE_239)
    message(STATUS "Linux libc: glibc < 2.39 (ICU download disabled)")
  else()
    message(STATUS "Linux libc: glibc >= 2.39")
  endif()
endif()

# 3. ICU
if(NOT COSYVOICE_NO_ICU)
  if(NOT COSYVOICE_ICU_VERSION MATCHES "^[0-9]+\\.[0-9]+(\\.[0-9]+)?$")
    message(FATAL_ERROR
      "COSYVOICE_ICU_VERSION='${COSYVOICE_ICU_VERSION}' is not an ICU version "
      "(expected e.g. 79.1). Pass -DCOSYVOICE_ICU_VERSION=<x.y>, or point "
      "-DICU_PREBUILT_DIR at an existing ICU tree.")
  endif()
  string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _icu_version_match "${COSYVOICE_ICU_VERSION}")
  set(_ICU_MAJOR "${CMAKE_MATCH_1}")
  set(_ICU_MINOR "${CMAKE_MATCH_2}")

  # Only a previous download lives in the default directory; a caller-supplied
  # ICU_PREBUILT_DIR wins unconditionally and is never deleted. Without this a
  # changed COSYVOICE_ICU_VERSION would silently keep the old tree.
  if(EXISTS "${ICU_PREBUILT_DIR}/include/unicode/uvernum.h"
     AND "${ICU_PREBUILT_DIR}" STREQUAL "${CMAKE_BINARY_DIR}/_deps/icu")
    file(STRINGS "${ICU_PREBUILT_DIR}/include/unicode/uvernum.h" _icu_cached_version
      REGEX "^#define U_ICU_VERSION \"")
    if(_icu_cached_version MATCHES "\"([^\"]+)\"")
      set(_ICU_CACHED_VERSION "${CMAKE_MATCH_1}")
      if(NOT _ICU_CACHED_VERSION STREQUAL COSYVOICE_ICU_VERSION)
        message(STATUS
          "ICU ${_ICU_CACHED_VERSION} in ${ICU_PREBUILT_DIR} does not match "
          "COSYVOICE_ICU_VERSION=${COSYVOICE_ICU_VERSION}; re-downloading")
        file(REMOVE_RECURSE "${ICU_PREBUILT_DIR}")
      endif()
    endif()
  endif()

  if(NOT EXISTS "${ICU_PREBUILT_DIR}/include/unicode/utypes.h")
    # Resolution order matches ONNX Runtime below: prebuilt tree -> system ICU ->
    # upstream download. The download is the fallback, not the default: the
    # distro ICU major tracks the Ubuntu release (24.04 ships libicuuc.so.74,
    # 26.04 ships .78) and the text normalizer's RBNF/CLDR output depends on the
    # major, so the release workflow removes the runner's libicu-dev to make
    # find_package() miss and force the download. The release comes from
    # COSYVOICE_ICU_VERSION (default 79.1) rather than a GitHub query: the
    # release workflow passes one version to every job, so the platforms agree.
    find_package(ICU COMPONENTS i18n uc data QUIET)

    if(ICU_FOUND)
      message(STATUS "Found ICU via find_package: ${ICU_INCLUDE_DIRS}")
    elseif(WIN32)
        message(STATUS "ICU not found. Downloading pre-built Windows binaries (ICU ${COSYVOICE_ICU_VERSION}) to ${ICU_PREBUILT_DIR}...")

        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
          set(_ICU_ASSET_ARCH "WinARM64")
        else()
          set(_ICU_ASSET_ARCH "Win64")
        endif()

        # The asset name carries the MSVC toolchain that produced it (78.x
        # shipped *-MSVC2022.zip, 79.x switched to *-MSVC2026.zip) and older
        # releases spell the tag with a dash (release-77-1). Probe both tag
        # spellings and the toolchains ICU has used: import libraries are
        # toolset-agnostic, so a newer build links and runs with an older MSVC.
        set(_ICU_CANDIDATES "")
        foreach(_tag "release-${COSYVOICE_ICU_VERSION}" "release-${_ICU_MAJOR}-${_ICU_MINOR}")
          foreach(_tc MSVC2026 MSVC2022 MSVC2019)
            list(APPEND _ICU_CANDIDATES "${COSYVOICE_ICU_VERSION}|${_tag}|${_tc}")
          endforeach()
        endforeach()

        set(ICU_ZIP_URL "")
        set(_ICU_ATTEMPTED "")
        file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
        foreach(_candidate IN LISTS _ICU_CANDIDATES)
          string(REPLACE "|" ";" _fields "${_candidate}")
          list(GET _fields 0 _icu_candidate_version)
          list(GET _fields 1 _icu_candidate_tag)
          list(GET _fields 2 _icu_candidate_toolset)
          set(_icu_candidate_url "https://github.com/unicode-org/icu/releases/download/${_icu_candidate_tag}/icu4c-${_icu_candidate_version}-${_ICU_ASSET_ARCH}-${_icu_candidate_toolset}.zip")
          message(STATUS "ICU download URL: ${_icu_candidate_url}")
          file(DOWNLOAD "${_icu_candidate_url}" "${CMAKE_BINARY_DIR}/_deps/icu.zip" STATUS DL_STATUS TLS_VERIFY ON)
          list(GET DL_STATUS 0 DL_ERR_CODE)
          if(DL_ERR_CODE EQUAL 0)
            set(ICU_ZIP_URL "${_icu_candidate_url}")
            set(_ICU_VERSION "${_icu_candidate_version}")
            set(_ICU_RELEASE_TAG "${_icu_candidate_tag}")
            break()
          endif()
          list(APPEND _ICU_ATTEMPTED "  ${_icu_candidate_url}")
        endforeach()

        if(ICU_ZIP_URL STREQUAL "")
          message(FATAL_ERROR "Failed to download ICU. Tried:\n${_ICU_ATTEMPTED}")
        endif()

        message(STATUS "Using ICU ${_ICU_VERSION} (${ICU_ZIP_URL})")

        file(MAKE_DIRECTORY "${ICU_PREBUILT_DIR}")
        execute_process(
          COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_BINARY_DIR}/_deps/icu.zip"
          WORKING_DIRECTORY "${ICU_PREBUILT_DIR}"
        )

        # Auto-detect actual ICU root after extraction.
        unset(_ICU_FOUND_ROOT)
        if(EXISTS "${ICU_PREBUILT_DIR}/include/unicode/utypes.h")
          set(_ICU_FOUND_ROOT "${ICU_PREBUILT_DIR}")
        endif()

        if(NOT _ICU_FOUND_ROOT)
          file(GLOB _ICU_DIRS LIST_DIRECTORIES true "${ICU_PREBUILT_DIR}/*")
          foreach(_dir IN LISTS _ICU_DIRS)
            if(EXISTS "${_dir}/include/unicode/utypes.h")
              set(_ICU_FOUND_ROOT "${_dir}")
              break()
            endif()
          endforeach()
        endif()

        if(_ICU_FOUND_ROOT)
          set(ICU_PREBUILT_DIR "${_ICU_FOUND_ROOT}" CACHE PATH "Path to custom prebuilt ICU" FORCE)
          message(STATUS "Using detected ICU root: ${ICU_PREBUILT_DIR}")
        else()
          message(FATAL_ERROR
            "ICU downloaded but could not locate include/unicode/utypes.h under ${CMAKE_BINARY_DIR}/_deps"
          )
        endif()
      elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        if(NOT COSYVOICE_LIBC_IS_GLIBC)
          message(FATAL_ERROR
            "The upstream Linux ICU tarball is built against glibc and cannot be "
            "used on this libc (musl/uClibc/bionic). Install the distro ICU "
            "development package (e.g. `apk add icu-dev` on Alpine), or point "
            "-DICU_PREBUILT_DIR at an ICU built for this libc. The prebuilt "
            "release archives are glibc-only as well.")
        elseif(NOT COSYVOICE_LIBC_GLIBC_GE_239)
          message(FATAL_ERROR
            "The ICU Linux tarballs are built on Ubuntu 24.04 and need "
            "glibc >= 2.39. Install the distro ICU development package (e.g. "
            "`apt install libicu-dev`), or point -DICU_PREBUILT_DIR at an ICU "
            "built for this system.")
        endif()

        message(STATUS "ICU not found. Downloading pre-built Linux binaries (ICU ${COSYVOICE_ICU_VERSION}) to ${ICU_PREBUILT_DIR}...")

        # Upstream publishes Linux binaries only for x86_64, and each release
        # carries builds for specific distros. Ubuntu 24.04 is the one the
        # release artifacts are built on (glibc 2.39) so it is probed first;
        # Ubuntu 22.04 (glibc 2.35) is only a fallback for older ICU releases
        # (78.x shipped 22.04, 79.x switched to 24.04). 26.04 is deliberately
        # not probed: that build is glibc 2.43 and would silently raise the
        # floor documented in the release notes.
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
          message(FATAL_ERROR
            "ICU publishes no Linux arm64 binary and no system ICU was found. "
            "Build ICU from source and point -DICU_PREBUILT_DIR at the install "
            "prefix (see docs/BUILD.md), or install the ICU development package "
            "(libicu-dev on Ubuntu).")
        endif()

        # Older releases spell the tag with a dash (release-77-1); probe both.
        set(_ICU_CANDIDATES "")
        foreach(_tag "release-${COSYVOICE_ICU_VERSION}" "release-${_ICU_MAJOR}-${_ICU_MINOR}")
          foreach(_sfx "Ubuntu24.04-x64" "Ubuntu22.04-x64")
            list(APPEND _ICU_CANDIDATES "${COSYVOICE_ICU_VERSION}|${_tag}|${_sfx}")
          endforeach()
        endforeach()

        set(ICU_TGZ_URL "")
        set(_ICU_ATTEMPTED "")
        file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
        foreach(_candidate IN LISTS _ICU_CANDIDATES)
          string(REPLACE "|" ";" _fields "${_candidate}")
          list(GET _fields 0 _icu_candidate_version)
          list(GET _fields 1 _icu_candidate_tag)
          list(GET _fields 2 _icu_candidate_suffix)
          set(_icu_candidate_url "https://github.com/unicode-org/icu/releases/download/${_icu_candidate_tag}/icu4c-${_icu_candidate_version}-${_icu_candidate_suffix}.tgz")
          message(STATUS "ICU download URL: ${_icu_candidate_url}")
          file(DOWNLOAD "${_icu_candidate_url}" "${CMAKE_BINARY_DIR}/_deps/icu.tgz" STATUS DL_STATUS TLS_VERIFY ON)
          list(GET DL_STATUS 0 DL_ERR_CODE)
          if(DL_ERR_CODE EQUAL 0)
            set(ICU_TGZ_URL "${_icu_candidate_url}")
            set(_ICU_VERSION "${_icu_candidate_version}")
            set(_ICU_RELEASE_TAG "${_icu_candidate_tag}")
            break()
          endif()
          list(APPEND _ICU_ATTEMPTED "  ${_icu_candidate_url}")
        endforeach()

        if(ICU_TGZ_URL STREQUAL "")
          message(FATAL_ERROR "Failed to download ICU. Tried:\n${_ICU_ATTEMPTED}")
        endif()

        message(STATUS "Using ICU ${_ICU_VERSION} (${ICU_TGZ_URL})")

        # The tarball is a DESTDIR-style tree (icu/usr/local/{include,lib}), so
        # strip three components to land on the prefix root. libicu{uc,i18n}
        # import the code, libicudata.so carries the CLDR tables.
        file(MAKE_DIRECTORY "${ICU_PREBUILT_DIR}")
        execute_process(
          COMMAND tar xzf "${CMAKE_BINARY_DIR}/_deps/icu.tgz" --strip-components=3 -C "${ICU_PREBUILT_DIR}"
          RESULT_VARIABLE _icu_tar_status
        )
        if(NOT _icu_tar_status EQUAL 0)
          message(FATAL_ERROR "Failed to extract the ICU archive (tar exit ${_icu_tar_status})")
        endif()
        if(NOT EXISTS "${ICU_PREBUILT_DIR}/include/unicode/utypes.h")
          message(FATAL_ERROR
            "ICU ${_ICU_VERSION} was extracted to ${ICU_PREBUILT_DIR} but "
            "include/unicode/utypes.h is missing; the upstream tarball layout changed")
        endif()
      elseif(ANDROID)
        message(FATAL_ERROR
          "ICU is not available for Android cross builds: the Linux download "
          "targets glibc and cannot be used. Provide an NDK-compatible ICU via "
          "-DICU_PREBUILT_DIR=<prefix>, or configure with -DCOSYVOICE_NO_ICU=ON.")
      else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
          pkg_check_modules(ICU QUIET IMPORTED_TARGET icu-i18n icu-uc icu-data)
        endif()

        if(ICU_FOUND)
          message(STATUS "Found ICU via pkg-config: ${ICU_INCLUDE_DIRS}")
          if(NOT TARGET ICU::uc)
            add_library(ICU::uc INTERFACE IMPORTED)
            target_link_libraries(ICU::uc INTERFACE PkgConfig::ICU)
          endif()
          if(NOT TARGET ICU::i18n)
            add_library(ICU::i18n INTERFACE IMPORTED)
            target_link_libraries(ICU::i18n INTERFACE PkgConfig::ICU)
          endif()
          if(NOT TARGET ICU::data)
            add_library(ICU::data INTERFACE IMPORTED)
            target_link_libraries(ICU::data INTERFACE PkgConfig::ICU)
          endif()
        else()
          message(FATAL_ERROR "ICU not found! Install the ICU development package (libicu-dev on Linux, icu4c on macOS), or make sure pkg-config can find it.")
        endif()
    endif()
  endif()

  if(EXISTS "${ICU_PREBUILT_DIR}/include/unicode/utypes.h")
    message(STATUS "Using prebuilt ICU from ${ICU_PREBUILT_DIR}")

    add_library(ICU::uc SHARED IMPORTED)
    add_library(ICU::i18n SHARED IMPORTED)

    if(WIN32)
      # ICU's Windows archives use per-arch output dirs:
      # Win64 -> bin64/lib64, WinARM64 -> binARM64/libARM64.
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
        set(_ICU_BIN_DIR "binARM64")
        set(_ICU_LIB_DIR "libARM64")
      else()
        set(_ICU_BIN_DIR "bin64")
        set(_ICU_LIB_DIR "lib64")
      endif()

      file(GLOB ICU_UC_DLL   "${ICU_PREBUILT_DIR}/${_ICU_BIN_DIR}/icuuc*.dll" "${ICU_PREBUILT_DIR}/${_ICU_LIB_DIR}/icuuc*.dll")
      file(GLOB ICU_I18N_DLL "${ICU_PREBUILT_DIR}/${_ICU_BIN_DIR}/icuin*.dll" "${ICU_PREBUILT_DIR}/${_ICU_LIB_DIR}/icuin*.dll")
      file(GLOB ICU_DT_DLL   "${ICU_PREBUILT_DIR}/${_ICU_BIN_DIR}/icudt*.dll" "${ICU_PREBUILT_DIR}/${_ICU_LIB_DIR}/icudt*.dll")

      list(LENGTH ICU_UC_DLL _icu_uc_len)
      list(LENGTH ICU_I18N_DLL _icu_i18n_len)
      list(LENGTH ICU_DT_DLL _icu_dt_len)

      if(_icu_uc_len EQUAL 0 OR _icu_i18n_len EQUAL 0 OR _icu_dt_len EQUAL 0)
        message(FATAL_ERROR
          "ICU root found at ${ICU_PREBUILT_DIR}, but required DLLs were not found in ${_ICU_BIN_DIR}/${_ICU_LIB_DIR}"
        )
      endif()

      list(GET ICU_UC_DLL 0 ICU_UC_DLL_PATH)
      list(GET ICU_I18N_DLL 0 ICU_I18N_DLL_PATH)
      list(GET ICU_DT_DLL 0 ICU_DT_DLL_PATH)

      add_library(ICU::data SHARED IMPORTED)

      set_target_properties(ICU::data PROPERTIES
        IMPORTED_LOCATION "${ICU_DT_DLL_PATH}"
        IMPORTED_IMPLIB "${ICU_PREBUILT_DIR}/${_ICU_LIB_DIR}/icudt.lib"
      )
      set_target_properties(ICU::uc PROPERTIES
        IMPORTED_LOCATION "${ICU_UC_DLL_PATH}"
        IMPORTED_IMPLIB "${ICU_PREBUILT_DIR}/${_ICU_LIB_DIR}/icuuc.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${ICU_PREBUILT_DIR}/include"
      )
      set_target_properties(ICU::i18n PROPERTIES
        IMPORTED_LOCATION "${ICU_I18N_DLL_PATH}"
        IMPORTED_IMPLIB "${ICU_PREBUILT_DIR}/${_ICU_LIB_DIR}/icuin.lib"
        INTERFACE_INCLUDE_DIRECTORIES "${ICU_PREBUILT_DIR}/include"
      )
    else()
      set_target_properties(ICU::uc PROPERTIES
        IMPORTED_LOCATION "${ICU_PREBUILT_DIR}/lib/libicuuc.so"
        INTERFACE_INCLUDE_DIRECTORIES "${ICU_PREBUILT_DIR}/include"
      )
      set_target_properties(ICU::i18n PROPERTIES
        IMPORTED_LOCATION "${ICU_PREBUILT_DIR}/lib/libicui18n.so"
        INTERFACE_INCLUDE_DIRECTORIES "${ICU_PREBUILT_DIR}/include"
      )
    endif()
  endif()
endif()

# 4. ONNX Runtime
if(NOT COSYVOICE_NO_FRONTEND)
    if(COSYVOICE_ORT_VERSION AND NOT COSYVOICE_ORT_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
        message(FATAL_ERROR
            "COSYVOICE_ORT_VERSION='${COSYVOICE_ORT_VERSION}' is not a version number (expected e.g. 1.32.0)")
    endif()

    set(_ORT_CACHED_VERSION "")
    if(EXISTS "${ORT_PREBUILT_DIR}/VERSION_NUMBER")
        file(READ "${ORT_PREBUILT_DIR}/VERSION_NUMBER" _ORT_CACHED_VERSION)
        string(STRIP "${_ORT_CACHED_VERSION}" _ORT_CACHED_VERSION)
    endif()

    # Auto-downloaded trees carry VERSION_NUMBER, so they can be replaced when
    # a different version is pinned. Custom directories without the marker are
    # never deleted.
    set(_ORT_PIN_REPLACE FALSE)
    if(COSYVOICE_ORT_VERSION AND NOT _ORT_CACHED_VERSION STREQUAL COSYVOICE_ORT_VERSION)
        if(_ORT_CACHED_VERSION)
            set(_ORT_PIN_REPLACE TRUE)
        elseif(EXISTS "${ORT_PREBUILT_DIR}/include/onnxruntime_c_api.h")
            message(WARNING
                "COSYVOICE_ORT_VERSION=${COSYVOICE_ORT_VERSION} was requested, but "
                "${ORT_PREBUILT_DIR} has no VERSION_NUMBER; using it as-is")
        endif()
    endif()

    if(NOT EXISTS "${ORT_PREBUILT_DIR}/include/onnxruntime_c_api.h" OR _ORT_PIN_REPLACE)
        if(_ORT_PIN_REPLACE)
            message(STATUS
                "ONNX Runtime ${_ORT_CACHED_VERSION} in ${ORT_PREBUILT_DIR} does not match "
                "COSYVOICE_ORT_VERSION=${COSYVOICE_ORT_VERSION}; re-downloading")
            file(REMOVE_RECURSE "${ORT_PREBUILT_DIR}")
        endif()

        unset(onnxruntime_FOUND)
        if(NOT COSYVOICE_ORT_VERSION)
            find_package(onnxruntime QUIET)
        endif()

        if(onnxruntime_FOUND)
            message(STATUS "Found ONNX Runtime via find_package")
            # find_package(onnxruntime) typically creates onnxruntime::onnxruntime,
            # but target_link_libraries(cosyvoice-frontend ... onnxruntime) uses the
            # bare name. Create a forwarding target so include dirs propagate.
            if(TARGET onnxruntime::onnxruntime AND NOT TARGET onnxruntime)
                get_target_property(_ort_inc_dirs onnxruntime::onnxruntime INTERFACE_INCLUDE_DIRECTORIES)
                message(STATUS "ONNX Runtime target: onnxruntime::onnxruntime")
                message(STATUS "ONNX Runtime include directories: ${_ort_inc_dirs}")
                add_library(onnxruntime INTERFACE IMPORTED)
                target_link_libraries(onnxruntime INTERFACE onnxruntime::onnxruntime)
            elseif(TARGET onnxruntime)
                get_target_property(_ort_inc_dirs onnxruntime INTERFACE_INCLUDE_DIRECTORIES)
                message(STATUS "ONNX Runtime target: onnxruntime")
                message(STATUS "ONNX Runtime include directories: ${_ort_inc_dirs}")
            endif()
            unset(_ort_inc_dirs)
        else()
            message(STATUS "ONNX Runtime not found. Downloading pre-built binaries to ${ORT_PREBUILT_DIR}...")

            if(COSYVOICE_ORT_VERSION)
                set(_ORT_VERSION "${COSYVOICE_ORT_VERSION}")
                set(_ORT_RELEASE_TAG "v${_ORT_VERSION}")
                message(STATUS "ONNX Runtime pinned to version=${_ORT_VERSION}")
            else()
                # GitHub's "latest" release may carry a non-version tag
                # (plugin EPs) and only reports one version; take the highest
                # vX.Y.Z tag instead.
                set(_ORT_FALLBACK_VERSION "1.32.0")
                set(_ORT_RELEASE_TAG "")
                cosyvoice_fetch_github_max_semver_tag("microsoft/onnxruntime" _ORT_RELEASE_TAG)

                if(_ORT_RELEASE_TAG MATCHES "^v([0-9]+\\.[0-9]+\\.[0-9]+)$")
                    set(_ORT_VERSION "${CMAKE_MATCH_1}")
                    message(STATUS "ONNX Runtime highest release: tag=${_ORT_RELEASE_TAG}, version=${_ORT_VERSION}")
                else()
                    set(_ORT_VERSION "${_ORT_FALLBACK_VERSION}")
                    set(_ORT_RELEASE_TAG "v${_ORT_FALLBACK_VERSION}")
                    message(WARNING
                        "Failed to query ONNX Runtime releases; falling back to version=${_ORT_VERSION}. "
                        "Pin a version with -DCOSYVOICE_ORT_VERSION=<x.y.z>.")
                endif()
            endif()

            if(WIN32)
                if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
                    set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/${_ORT_RELEASE_TAG}/onnxruntime-win-arm64-${_ORT_VERSION}.zip")
                    set(ORT_DIR "onnxruntime-win-arm64-${_ORT_VERSION}")
                else()
                    set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/${_ORT_RELEASE_TAG}/onnxruntime-win-x64-${_ORT_VERSION}.zip")
                    set(ORT_DIR "onnxruntime-win-x64-${_ORT_VERSION}")
                endif()
                set(ORT_EXT "zip")
            elseif(APPLE)
                # Apple silicon only, matching the arm64-only macOS artifacts;
                # Intel Macs have to point -DORT_PREBUILT_DIR at their own copy.
                set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/${_ORT_RELEASE_TAG}/onnxruntime-osx-arm64-${_ORT_VERSION}.tgz")
                set(ORT_DIR "onnxruntime-osx-arm64-${_ORT_VERSION}")
                set(ORT_EXT "tgz")
            else()
                if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
                    set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/${_ORT_RELEASE_TAG}/onnxruntime-linux-aarch64-${_ORT_VERSION}.tgz")
                    set(ORT_DIR "onnxruntime-linux-aarch64-${_ORT_VERSION}")
                else()
                    set(ORT_URL "https://github.com/microsoft/onnxruntime/releases/download/${_ORT_RELEASE_TAG}/onnxruntime-linux-x64-${_ORT_VERSION}.tgz")
                    set(ORT_DIR "onnxruntime-linux-x64-${_ORT_VERSION}")
                endif()
                set(ORT_EXT "tgz")
            endif()

            message(STATUS "ONNX Runtime download URL: ${ORT_URL}")
            
            file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
            file(DOWNLOAD ${ORT_URL} "${CMAKE_BINARY_DIR}/_deps/ort.${ORT_EXT}" STATUS DL_STATUS)
            list(GET DL_STATUS 0 DL_ERR_CODE)
            if(DL_ERR_CODE EQUAL 0)
                execute_process(COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_BINARY_DIR}/_deps/ort.${ORT_EXT}" WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/_deps/")
                file(RENAME "${CMAKE_BINARY_DIR}/_deps/${ORT_DIR}" "${ORT_PREBUILT_DIR}")
            else()
                message(FATAL_ERROR "Failed to download ONNX Runtime from ${ORT_URL}")
            endif()
        endif()
    elseif(_ORT_CACHED_VERSION)
        message(STATUS "Using cached ONNX Runtime ${_ORT_CACHED_VERSION} from ${ORT_PREBUILT_DIR}")
    endif()

    if(EXISTS "${ORT_PREBUILT_DIR}/include/onnxruntime_c_api.h")
        message(STATUS "Using prebuilt ONNX Runtime from ${ORT_PREBUILT_DIR}")
        message(STATUS "Prebuilt ONNX Runtime include directory: ${ORT_PREBUILT_DIR}/include")
        add_library(onnxruntime SHARED IMPORTED)
        if(WIN32)
            set_target_properties(onnxruntime PROPERTIES
                IMPORTED_LOCATION "${ORT_PREBUILT_DIR}/lib/onnxruntime.dll"
                IMPORTED_IMPLIB "${ORT_PREBUILT_DIR}/lib/onnxruntime.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${ORT_PREBUILT_DIR}/include"
            )
        elseif(APPLE)
            set_target_properties(onnxruntime PROPERTIES
                IMPORTED_LOCATION "${ORT_PREBUILT_DIR}/lib/libonnxruntime.dylib"
                INTERFACE_INCLUDE_DIRECTORIES "${ORT_PREBUILT_DIR}/include"
            )
        else()
            set_target_properties(onnxruntime PROPERTIES
                IMPORTED_LOCATION "${ORT_PREBUILT_DIR}/lib/libonnxruntime.so"
                INTERFACE_INCLUDE_DIRECTORIES "${ORT_PREBUILT_DIR}/include"
            )
        endif()
    endif()
endif()

# Look up the newest BtbN build for the requested Windows/Linux architecture.
# Upstream no longer publishes a stable "latest" release tag: the rolling
# autobuild release uses commit-stamped asset names, so resolve the asset (and
# its extracted directory) through the GitHub API.
function(cosyvoice_resolve_btbn_ffmpeg _arch _out_url _out_dir)
    set(_release_json "${CMAKE_BINARY_DIR}/_deps/btbn-ffmpeg-release.json")
    file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
    set(_http_headers
        "HTTPHEADER" "Accept: application/vnd.github+json"
        "HTTPHEADER" "User-Agent: cosyvoice-cmake"
    )
    if(DEFINED ENV{GITHUB_TOKEN} AND NOT "$ENV{GITHUB_TOKEN}" STREQUAL "")
        list(APPEND _http_headers "HTTPHEADER" "Authorization: Bearer $ENV{GITHUB_TOKEN}")
    endif()

    set(_dl_code 1)
    foreach(_attempt RANGE 1 3)
        file(DOWNLOAD
            "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest"
            "${_release_json}"
            STATUS _dl_status
            TIMEOUT 60
            TLS_VERIFY ON
            ${_http_headers}
        )
        list(GET _dl_status 0 _dl_code)
        if(_dl_code EQUAL 0)
            break()
        endif()
        if(NOT _attempt EQUAL 3)
            execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 2)
        endif()
    endforeach()
    if(NOT _dl_code EQUAL 0)
        message(FATAL_ERROR
            "Failed to query the latest BtbN FFmpeg release: ${_dl_status}")
    endif()

    file(READ "${_release_json}" _release_json_text)
    string(JSON _asset_count LENGTH "${_release_json_text}" assets)
    if(_asset_count EQUAL 0)
        message(FATAL_ERROR "The latest BtbN FFmpeg release has no assets")
    endif()

    math(EXPR _last_asset "${_asset_count} - 1")
    set(_found FALSE)
    foreach(_index RANGE 0 ${_last_asset})
        string(JSON _asset_name GET "${_release_json_text}" assets ${_index} name)
        if(_asset_name MATCHES "^ffmpeg-n9\\.1-.+-${_arch}-lgpl-shared-9\\.1\\.zip$"
           OR _asset_name MATCHES "^ffmpeg-n9\\.1-.+-${_arch}-lgpl-shared-9\\.1\\.tar\\.xz$")
            string(JSON _asset_url GET "${_release_json_text}" assets ${_index} browser_download_url)
            string(REGEX REPLACE "\\.(zip|tar\\.xz)$" "" _asset_dir "${_asset_name}")
            set(${_out_url} "${_asset_url}" PARENT_SCOPE)
            set(${_out_dir} "${_asset_dir}" PARENT_SCOPE)
            set(_found TRUE)
            break()
        endif()
    endforeach()

    if(NOT _found)
        message(FATAL_ERROR
            "The latest BtbN FFmpeg release has no FFmpeg 9.1 LGPL shared "
            "asset for ${_arch}")
    endif()
endfunction()

# 5. FFmpeg (optional, only needed for audio when using FFMPEG backend)
if(COSYVOICE_AUDIO_BACKEND STREQUAL "FFMPEG")
    set(FFMPEG_FOUND FALSE)

    # Resolution order mirrors ONNX Runtime: FFMPEG_PREBUILT_DIR -> system
    # FFmpeg (pkg-config, then headers/libraries) -> pinned upstream download.
    # Windows and Linux download the same BtbN build, so the linked soname is
    # identical on both (avcodec-63.dll / libavcodec.so.63) and independent of
    # whichever FFmpeg major the build host ships. macOS downloads the LGPLv3
    # shared build from ispysoftware/agentdvr-ffmpeg-build and, because that
    # archive is runtime-only, also the matching FFmpeg release tarball for its
    # public headers; the release artifacts then link
    # @rpath/libavcodec.63.dylib and never Homebrew's GPL build (which remains
    # the documented runtime fallback).
    # Android skips host pkg-config and never takes the glibc download: the NDK
    # build supplies FFMPEG_PREBUILT_DIR or uses the MINIAUDIO backend.
    if(NOT EXISTS "${FFMPEG_PREBUILT_DIR}/include/libavcodec/avcodec.h" AND NOT ANDROID)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(FFMPEG_PC QUIET IMPORTED_TARGET libavcodec libavformat libavutil libswresample)
        endif()

        if(FFMPEG_PC_FOUND)
            message(STATUS "Found FFmpeg via pkg-config: ${FFMPEG_PC_LINK_LIBRARIES}")
            add_library(ffmpeg INTERFACE IMPORTED)
            target_link_libraries(ffmpeg INTERFACE PkgConfig::FFMPEG_PC)
            set(FFMPEG_FOUND TRUE)
        else()
            find_path(FFMPEG_INCLUDE_DIR NAMES libavcodec/avcodec.h HINTS
                "/opt/homebrew/include" "/usr/local/include"
                "/usr/include/x86_64-linux-gnu" "/usr/include/aarch64-linux-gnu"
                "/usr/include/arm-linux-gnueabihf" "/usr/include/arm-linux-gnueabi"
                "/usr/include"
            )
            find_library(FFMPEG_AVCODEC_LIBRARY NAMES avcodec HINTS
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )
            find_library(FFMPEG_AVFORMAT_LIBRARY NAMES avformat HINTS
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )
            find_library(FFMPEG_AVUTIL_LIBRARY NAMES avutil HINTS
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )
            find_library(FFMPEG_SWRESAMPLE_LIBRARY NAMES swresample HINTS
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )

            if(FFMPEG_INCLUDE_DIR AND FFMPEG_AVCODEC_LIBRARY AND FFMPEG_AVFORMAT_LIBRARY AND FFMPEG_AVUTIL_LIBRARY AND FFMPEG_SWRESAMPLE_LIBRARY)
                message(STATUS "Found FFmpeg: ${FFMPEG_INCLUDE_DIR}")
                add_library(ffmpeg INTERFACE IMPORTED)
                set_target_properties(ffmpeg PROPERTIES
                    INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIR}"
                    INTERFACE_LINK_LIBRARIES "${FFMPEG_AVCODEC_LIBRARY};${FFMPEG_AVFORMAT_LIBRARY};${FFMPEG_AVUTIL_LIBRARY};${FFMPEG_SWRESAMPLE_LIBRARY}"
                )
                set(FFMPEG_FOUND TRUE)
            endif()
        endif()
    endif()

    # Download the pinned upstream build when neither a prebuilt tree nor a
    # system FFmpeg is available. Only Windows, Linux and macOS have a download
    # here; macOS has no upstream build that ships headers, so its branch
    # fetches the FFmpeg release tarball as well.
    if(NOT FFMPEG_FOUND AND NOT EXISTS "${FFMPEG_PREBUILT_DIR}/include/libavcodec/avcodec.h")
        if(WIN32)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
                set(_FFMPEG_ARCH "winarm64")
            else()
                set(_FFMPEG_ARCH "win64")
            endif()
            cosyvoice_resolve_btbn_ffmpeg("${_FFMPEG_ARCH}" FFMPEG_URL FFMPEG_DIR)

            message(STATUS "FFmpeg not found. Downloading pre-built binaries to ${FFMPEG_PREBUILT_DIR}...")
            file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
            file(DOWNLOAD "${FFMPEG_URL}" "${CMAKE_BINARY_DIR}/_deps/ffmpeg.zip" STATUS DL_STATUS)
            list(GET DL_STATUS 0 DL_ERR_CODE)

            if(DL_ERR_CODE EQUAL 0)
                execute_process(
                    COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_BINARY_DIR}/_deps/ffmpeg.zip"
                    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/_deps"
                )
                file(RENAME "${CMAKE_BINARY_DIR}/_deps/${FFMPEG_DIR}" "${FFMPEG_PREBUILT_DIR}")
            else()
                message(FATAL_ERROR "Failed to download FFmpeg from ${FFMPEG_URL}")
            endif()
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            if(NOT COSYVOICE_LIBC_IS_GLIBC)
                message(FATAL_ERROR
                    "The upstream Linux FFmpeg build (BtbN) is built against glibc "
                    "and cannot be used on this libc (musl/uClibc/bionic). Install "
                    "the distro FFmpeg development package (e.g. `apk add ffmpeg-dev`), "
                    "point -DFFMPEG_PREBUILT_DIR at a build for this libc, or use "
                    "-DCOSYVOICE_AUDIO_BACKEND=MINIAUDIO.")
            endif()
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
                set(_FFMPEG_ARCH "linuxarm64")
            else()
                set(_FFMPEG_ARCH "linux64")
            endif()
            cosyvoice_resolve_btbn_ffmpeg("${_FFMPEG_ARCH}" FFMPEG_URL FFMPEG_DIR)

            message(STATUS "FFmpeg not found. Downloading pre-built binaries to ${FFMPEG_PREBUILT_DIR}...")
            file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
            file(DOWNLOAD "${FFMPEG_URL}" "${CMAKE_BINARY_DIR}/_deps/ffmpeg.tar.xz" STATUS DL_STATUS TLS_VERIFY ON)
            list(GET DL_STATUS 0 DL_ERR_CODE)

            if(DL_ERR_CODE EQUAL 0)
                execute_process(
                    COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_BINARY_DIR}/_deps/ffmpeg.tar.xz"
                    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/_deps"
                )
                if(NOT EXISTS "${CMAKE_BINARY_DIR}/_deps/${FFMPEG_DIR}")
                    message(FATAL_ERROR
                        "FFmpeg archive extracted, but ${FFMPEG_DIR} is missing; "
                        "the BtbN layout changed")
                endif()
                file(RENAME "${CMAKE_BINARY_DIR}/_deps/${FFMPEG_DIR}" "${FFMPEG_PREBUILT_DIR}")
            else()
                message(FATAL_ERROR "Failed to download FFmpeg from ${FFMPEG_URL}")
            endif()
        elseif(APPLE)
            # Two downloads: the runtime-only LGPL archive (shared libraries,
            # no headers) and the matching FFmpeg release for the public
            # headers. configure generates exactly one header the tarball does
            # not carry (libavutil/avconfig.h); it is written below.
            #
            # The artifact is arm64 only: the archive also publishes an x86_64
            # build, but that path is deliberately not wired up.
            # CMAKE_SYSTEM_PROCESSOR is lowercase "arm64" on macOS (not the
            # "ARM64"/"aarch64" the branches above test for) and MATCHES is
            # case-sensitive, hence the explicit lowercase comparison.
            # CMAKE_OSX_ARCHITECTURES wins when the caller overrides the target
            # architecture.
            set(_FFMPEG_MACOS_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
            if(CMAKE_OSX_ARCHITECTURES)
                # A universal build arrives as a list ("arm64;x86_64"), which the
                # quoted comparison below rejects together with plain x86_64.
                set(_FFMPEG_MACOS_ARCH "${CMAKE_OSX_ARCHITECTURES}")
            endif()
            string(TOLOWER "${_FFMPEG_MACOS_ARCH}" _FFMPEG_MACOS_ARCH)
            if(NOT _FFMPEG_MACOS_ARCH STREQUAL "arm64")
                message(FATAL_ERROR
                    "CosyVoice's macOS FFmpeg download is an Apple silicon build, but "
                    "CMAKE_SYSTEM_PROCESSOR is '${CMAKE_SYSTEM_PROCESSOR}' and "
                    "CMAKE_OSX_ARCHITECTURES is '${CMAKE_OSX_ARCHITECTURES}'. On an Intel Mac "
                    "(or for a universal build) provide your own FFmpeg 9.1 via "
                    "-DFFMPEG_PREBUILT_DIR=<prefix>, or configure with "
                    "-DCOSYVOICE_AUDIO_BACKEND=MINIAUDIO.")
            endif()
            set(_FFMPEG_LGPL_URL
                "https://github.com/ispysoftware/agentdvr-ffmpeg-build/releases/download/v9.1/ffmpeg9.1-lgpl-macos-arm64-notarized.zip")
            set(_FFMPEG_HEADERS_URL "https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz")
            set(_FFMPEG_HEADERS_DIR "ffmpeg-9.1")

            message(STATUS "FFmpeg not found. Downloading pre-built binaries to ${FFMPEG_PREBUILT_DIR}...")
            file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/_deps")
            set(_FFMPEG_LGPL_DIR "${CMAKE_BINARY_DIR}/_deps/ffmpeg-macos-lgpl")
            # Start from a clean tree: a previous failed configure must not be
            # mistaken for a complete prebuilt FFmpeg.
            file(REMOVE_RECURSE "${_FFMPEG_LGPL_DIR}" "${FFMPEG_PREBUILT_DIR}")
            file(MAKE_DIRECTORY "${_FFMPEG_LGPL_DIR}")

            file(DOWNLOAD "${_FFMPEG_LGPL_URL}" "${CMAKE_BINARY_DIR}/_deps/ffmpeg-macos.zip"
                STATUS DL_STATUS TLS_VERIFY ON)
            list(GET DL_STATUS 0 DL_ERR_CODE)
            if(DL_ERR_CODE EQUAL 0)
                execute_process(
                    COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_BINARY_DIR}/_deps/ffmpeg-macos.zip"
                    WORKING_DIRECTORY "${_FFMPEG_LGPL_DIR}"
                    RESULT_VARIABLE _ffmpeg_untar
                )
                if(NOT _ffmpeg_untar EQUAL 0)
                    message(FATAL_ERROR "Failed to extract FFmpeg from ${_FFMPEG_LGPL_URL}")
                endif()
                if(NOT EXISTS "${_FFMPEG_LGPL_DIR}/lib/libavcodec.dylib")
                    message(FATAL_ERROR
                        "FFmpeg archive extracted, but lib/libavcodec.dylib is missing; "
                        "the AgentDVR layout changed")
                endif()
            else()
                list(GET DL_STATUS 1 DL_ERR_MSG)
                message(FATAL_ERROR "Failed to download FFmpeg from ${_FFMPEG_LGPL_URL}: ${DL_ERR_MSG}")
            endif()

            file(DOWNLOAD "${_FFMPEG_HEADERS_URL}" "${CMAKE_BINARY_DIR}/_deps/ffmpeg-headers.tar.xz"
                STATUS DL_STATUS TLS_VERIFY ON)
            list(GET DL_STATUS 0 DL_ERR_CODE)
            if(DL_ERR_CODE EQUAL 0)
                set(_FFMPEG_HEADERS_TMP "${CMAKE_BINARY_DIR}/_deps/ffmpeg-headers")
                file(REMOVE_RECURSE "${_FFMPEG_HEADERS_TMP}")
                file(MAKE_DIRECTORY "${_FFMPEG_HEADERS_TMP}")
                execute_process(
                    COMMAND ${CMAKE_COMMAND} -E tar xf "${CMAKE_BINARY_DIR}/_deps/ffmpeg-headers.tar.xz"
                    WORKING_DIRECTORY "${_FFMPEG_HEADERS_TMP}"
                    RESULT_VARIABLE _ffmpeg_untar
                )
                if(NOT _ffmpeg_untar EQUAL 0)
                    message(FATAL_ERROR "Failed to extract FFmpeg headers from ${_FFMPEG_HEADERS_URL}")
                endif()
            else()
                list(GET DL_STATUS 1 DL_ERR_MSG)
                message(FATAL_ERROR "Failed to download FFmpeg headers from ${_FFMPEG_HEADERS_URL}: ${DL_ERR_MSG}")
            endif()

            set(_FFMPEG_HEADERS_SRC "${_FFMPEG_HEADERS_TMP}/${_FFMPEG_HEADERS_DIR}")
            if(NOT EXISTS "${_FFMPEG_HEADERS_SRC}/libavcodec/avcodec.h")
                message(FATAL_ERROR
                    "FFmpeg headers archive extracted, but "
                    "${_FFMPEG_HEADERS_DIR}/libavcodec/avcodec.h is missing; "
                    "the ffmpeg.org layout changed")
            endif()

            # Install the shared libraries, then the public headers. Nested
            # architecture headers are harmless; nothing here is shipped.
            file(RENAME "${_FFMPEG_LGPL_DIR}" "${FFMPEG_PREBUILT_DIR}")
            foreach(_FFMPEG_LIB IN ITEMS libavcodec libavformat libavutil libswresample)
                file(COPY "${_FFMPEG_HEADERS_SRC}/${_FFMPEG_LIB}/"
                    DESTINATION "${FFMPEG_PREBUILT_DIR}/include/${_FFMPEG_LIB}"
                    FILES_MATCHING PATTERN "*.h")
            endforeach()

            # arm64 is little-endian and tolerates unaligned access. These are
            # the only definitions configure puts in avconfig.h, and
            # libavutil/{macros,pixfmt,bswap,intreadwrite}.h include it.
            file(WRITE "${FFMPEG_PREBUILT_DIR}/include/libavutil/avconfig.h"
                "/* Generated by cmake/Dependencies.cmake; FFmpeg's configure emits this file. */\n"
                "#ifndef AVUTIL_AVCONFIG_H\n"
                "#define AVUTIL_AVCONFIG_H\n"
                "#define AV_HAVE_BIGENDIAN 0\n"
                "#define AV_HAVE_FAST_UNALIGNED 1\n"
                "#endif /* AVUTIL_AVCONFIG_H */\n")

            file(REMOVE_RECURSE "${_FFMPEG_HEADERS_TMP}")
        elseif(ANDROID)
            message(FATAL_ERROR
                "FFmpeg is not available for Android cross builds: the Linux "
                "download targets glibc and cannot be used. Provide an "
                "NDK-compatible FFmpeg via -DFFMPEG_PREBUILT_DIR=<prefix>, or "
                "configure with -DCOSYVOICE_AUDIO_BACKEND=MINIAUDIO.")
        else()
            message(FATAL_ERROR
                "FFmpeg not found. Install FFmpeg with pkg-config (or the "
                "distribution's development package) and point PKG_CONFIG_PATH "
                "at it, or set FFMPEG_PREBUILT_DIR to a prebuilt FFmpeg tree.")
        endif()
    endif()

    if(NOT FFMPEG_FOUND AND EXISTS "${FFMPEG_PREBUILT_DIR}/include/libavcodec/avcodec.h")
        message(STATUS "Using FFmpeg from ${FFMPEG_PREBUILT_DIR}")
        add_library(ffmpeg INTERFACE IMPORTED)

        if(WIN32)
            # Only the four modules the frontend links are runtime
            # dependencies. The BtbN tree also ships avdevice/avfilter/
            # postproc/swscale, which nothing here imports: copying them into
            # bin would leave dead weight there (and the packaging step used to
            # record all of them as "linked, not bundled").
            file(GLOB FFMPEG_RUNTIME_SHARED_LIBS
                "${FFMPEG_PREBUILT_DIR}/bin/avcodec-*.dll"
                "${FFMPEG_PREBUILT_DIR}/bin/avformat-*.dll"
                "${FFMPEG_PREBUILT_DIR}/bin/avutil-*.dll"
                "${FFMPEG_PREBUILT_DIR}/bin/swresample-*.dll"
            )
            list(LENGTH FFMPEG_RUNTIME_SHARED_LIBS _ffmpeg_dlls_len)
            if(_ffmpeg_dlls_len EQUAL 0)
                message(FATAL_ERROR "FFmpeg DLLs not found in ${FFMPEG_PREBUILT_DIR}/bin")
            endif()

            set_target_properties(ffmpeg PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_PREBUILT_DIR}/include"
                INTERFACE_LINK_LIBRARIES
                    "${FFMPEG_PREBUILT_DIR}/lib/avcodec.lib;${FFMPEG_PREBUILT_DIR}/lib/avformat.lib;${FFMPEG_PREBUILT_DIR}/lib/avutil.lib;${FFMPEG_PREBUILT_DIR}/lib/swresample.lib"
            )
        else()
            file(GLOB FFMPEG_SHARED_LIBS
                "${FFMPEG_PREBUILT_DIR}/lib/libavcodec.so"
                "${FFMPEG_PREBUILT_DIR}/lib/libavcodec.so.*"
                "${FFMPEG_PREBUILT_DIR}/lib/libavcodec.dylib"
                "${FFMPEG_PREBUILT_DIR}/lib/libavformat.so"
                "${FFMPEG_PREBUILT_DIR}/lib/libavformat.so.*"
                "${FFMPEG_PREBUILT_DIR}/lib/libavformat.dylib"
                "${FFMPEG_PREBUILT_DIR}/lib/libavutil.so"
                "${FFMPEG_PREBUILT_DIR}/lib/libavutil.so.*"
                "${FFMPEG_PREBUILT_DIR}/lib/libavutil.dylib"
                "${FFMPEG_PREBUILT_DIR}/lib/libswresample.so"
                "${FFMPEG_PREBUILT_DIR}/lib/libswresample.so.*"
                "${FFMPEG_PREBUILT_DIR}/lib/libswresample.dylib"
            )
            list(LENGTH FFMPEG_SHARED_LIBS _ffmpeg_shared_len)
            if(_ffmpeg_shared_len EQUAL 0)
                message(FATAL_ERROR "FFmpeg shared libraries not found in ${FFMPEG_PREBUILT_DIR}/lib")
            endif()
            set(FFMPEG_RUNTIME_SHARED_LIBS ${FFMPEG_SHARED_LIBS})

            find_library(FFMPEG_AVCODEC_LIBRARY NAMES avcodec HINTS
                "${FFMPEG_PREBUILT_DIR}/lib"
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )
            find_library(FFMPEG_AVFORMAT_LIBRARY NAMES avformat HINTS
                "${FFMPEG_PREBUILT_DIR}/lib"
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )
            find_library(FFMPEG_AVUTIL_LIBRARY NAMES avutil HINTS
                "${FFMPEG_PREBUILT_DIR}/lib"
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )
            find_library(FFMPEG_SWRESAMPLE_LIBRARY NAMES swresample HINTS
                "${FFMPEG_PREBUILT_DIR}/lib"
                "/opt/homebrew/lib" "/usr/local/lib"
                "/usr/lib/x86_64-linux-gnu" "/usr/lib/aarch64-linux-gnu"
                "/usr/lib/arm-linux-gnueabihf" "/usr/lib/arm-linux-gnueabi"
                "/usr/lib" "/usr/lib64"
            )

            if(NOT FFMPEG_AVCODEC_LIBRARY OR NOT FFMPEG_AVFORMAT_LIBRARY OR NOT FFMPEG_AVUTIL_LIBRARY OR NOT FFMPEG_SWRESAMPLE_LIBRARY)
                message(FATAL_ERROR "FFmpeg libraries not found in ${FFMPEG_PREBUILT_DIR}.")
            endif()

            set_target_properties(ffmpeg PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_PREBUILT_DIR}/include"
                INTERFACE_LINK_LIBRARIES "${FFMPEG_AVCODEC_LIBRARY};${FFMPEG_AVFORMAT_LIBRARY};${FFMPEG_AVUTIL_LIBRARY};${FFMPEG_SWRESAMPLE_LIBRARY}"
            )
        endif()
        set(FFMPEG_FOUND TRUE)
    endif()

    if(NOT FFMPEG_FOUND)
        message(FATAL_ERROR "FFmpeg not found. Install FFmpeg with pkg-config (or the distribution's development package), or set FFMPEG_PREBUILT_DIR to a prebuilt FFmpeg tree.")
    endif()
endif()
