#pragma once

#include "common.h"

#include <vector>
#include <chrono>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <string_view>

std::string to_lower(std::string value);
int str_casecmp(const char* lhs, const char* rhs);
std::string trim_copy(const std::string& value);
double elapsed_ms(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to);
double bytes_to_mib(size_t bytes);
bool parse_float_arg(std::string_view value, float* result);
bool parse_uint32_arg(std::string_view value, uint32_t* result);
bool parse_int_arg(std::string_view value, int* result);
bool parse_uint16_port(const std::string& value, uint16_t* result);
bool parse_bool_arg(std::string_view value, bool* result);
bool parse_size_arg(std::string_view value, uint64_t* result);
bool parse_sched_reserve_arg(std::string_view value, uint32_t* frames);
bool is_sched_reserve_off_arg(std::string_view value);
bool is_valid_sched_reserve_env(std::string_view value);

// Default --memory-pool size for the tools. The library keeps 0 = disabled, so API
// callers opt in explicitly or through COSYVOICE_MEMORY_POOL_BYTES.
inline constexpr uint64_t kDefaultMemoryPoolBytes = 4ull * 1024 * 1024;

// Reads COSYVOICE_MEMORY_POOL_BYTES when it holds a plain byte count, matching the
// library's own parser. Tools pass 0 (defer to the variable) when this returns true.
bool memory_pool_env_bytes(uint64_t* bytes);

// Resolves the pool size a tool passes to cosyvoice_init_runtime(): an explicit
// --memory-pool value wins, otherwise a valid COSYVOICE_MEMORY_POOL_BYTES is left to
// the library (0), otherwise the tool default applies.
size_t resolve_memory_pool_bytes(bool explicit_value, uint64_t value);

std::string get_local_timestamp_ms();
bool read_line_utf8(std::string& line);

#ifdef _WIN32
int tool_entry(int argc, char** argv);
#else
#define tool_entry main
#endif
