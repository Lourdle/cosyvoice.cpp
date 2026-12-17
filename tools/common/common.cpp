#include "tool_common.h"

#ifdef _WIN32
    #define NOMINMAX
    #include <Windows.h>
    #include <shellapi.h>
#else
    #include <strings.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <format>
#include <iostream>
#include <limits>
#include <memory>

std::string to_lower(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return value;
}

std::string trim_copy(const std::string& value)
{
    size_t start = 0;
    size_t end = value.size();
    while (start < end && std::isspace(static_cast<unsigned char>(value[start])))
        ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])))
        --end;
    return value.substr(start, end - start);
}

double elapsed_ms(std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to)
{
    return std::chrono::duration<double, std::milli>(to - from).count();
}

double bytes_to_mib(size_t bytes)
{
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

int str_casecmp(const char* lhs, const char* rhs)
{
#ifdef _WIN32
    return _stricmp(lhs, rhs);
#else
    return strcasecmp(lhs, rhs);
#endif
}

bool parse_float_arg(std::string_view value, float* result)
{
    // std::from_chars only handles floating point from C++23 on, and libc++
    // ships that overload exclusively on macOS 26+, while the release artifacts
    // target macOS 14.0. strtof keeps the same contract here: the whole
    // argument must be consumed, no leading '+' or whitespace (strtof accepts
    // both, from_chars does not), and out-of-range values are rejected. The
    // tools never call setlocale(), so LC_NUMERIC stays "C" and '.' is the
    // decimal point.
    if (value.empty() || value.front() == '+' || std::isspace(static_cast<unsigned char>(value.front())))
        return false;
    // strtof additionally accepts hex floats ("0x1p3"), which from_chars
    // rejected; no legitimate argument needs those.
    if (value.find_first_of("xX") != std::string_view::npos)
        return false;

    const std::string text(value);
    char* end = nullptr;
    errno = 0;
    const float parsed = std::strtof(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size())
        return false;

    *result = parsed;
    return true;
}

bool parse_uint32_arg(std::string_view value, uint32_t* result)
{
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), *result);
    return ec == std::errc{} && ptr == value.data() + value.size();
}

bool parse_int_arg(std::string_view value, int* result)
{
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), *result);
    return ec == std::errc{} && ptr == value.data() + value.size();
}

bool parse_uint16_port(const std::string& value, uint16_t* result)
{
    uint32_t parsed = 0;
    if (!parse_uint32_arg(value, &parsed) || parsed == 0 || parsed > 65535)
        return false;
    *result = static_cast<uint16_t>(parsed);
    return true;
}

bool parse_bool_arg(std::string_view value, bool* result)
{
    const auto lowered = to_lower(std::string(value));
    if (lowered == "1" || lowered == "yes" || lowered == "true" || lowered == "on")
    {
        *result = true;
        return true;
    }
    if (lowered == "0" || lowered == "no" || lowered == "false" || lowered == "off")
    {
        *result = false;
        return true;
    }
    return false;
}

bool parse_size_arg(std::string_view value, uint64_t* result)
{
    if (value.empty())
        return false;

    uint64_t number = 0;
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), number);
    if (ec != std::errc{})
        return false;

    if (ptr == value.data() + value.size())
    {
        *result = number;
        return true;
    }

    const auto suffix = to_lower(std::string(ptr, value.data() + value.size()));
    uint64_t multiplier = 0;
    if (suffix == "k" || suffix == "kb" || suffix == "kib")
        multiplier = 1024ull;
    else if (suffix == "m" || suffix == "mb" || suffix == "mib")
        multiplier = 1024ull * 1024ull;
    else if (suffix == "g" || suffix == "gb" || suffix == "gib")
        multiplier = 1024ull * 1024ull * 1024ull;
    else
        return false;

    if (number > (std::numeric_limits<uint64_t>::max)() / multiplier)
        return false;

    *result = number * multiplier;
    return true;
}

bool parse_sched_reserve_arg(std::string_view value, uint32_t* frames)
{
    if (to_lower(std::string(value)) == "auto")
    {
        *frames = 0;
        return true;
    }
    return parse_uint32_arg(value, frames);
}

bool is_sched_reserve_off_arg(std::string_view value)
{
    return to_lower(std::string(value)) == "off";
}

bool is_valid_sched_reserve_env(std::string_view value)
{
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())))
        value.remove_prefix(1);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
        value.remove_suffix(1);
    if (value.empty())
        return false;

    int64_t number = 0;
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), number);
    return ec == std::errc{} && ptr == value.data() + value.size() && number >= 0;
}

bool memory_pool_env_bytes(uint64_t* bytes)
{
    const auto env = get_env_var("COSYVOICE_MEMORY_POOL_BYTES");
    if (!env)
        return false;

    std::string_view value(*env);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front())))
        value.remove_prefix(1);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back())))
        value.remove_suffix(1);
    if (value.empty())
        return false;

    uint64_t parsed = 0;
    const auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (ec != std::errc{} || ptr != value.data() + value.size())
        return false;

    *bytes = parsed;
    return true;
}

size_t resolve_memory_pool_bytes(bool explicit_value, uint64_t value)
{
    if (explicit_value)
        return static_cast<size_t>(value);

    uint64_t env_bytes = 0;
    if (memory_pool_env_bytes(&env_bytes))
        return 0;
    return static_cast<size_t>(kDefaultMemoryPoolBytes);
}

std::string get_local_timestamp_ms()
{
    const auto now = std::chrono::system_clock::now();
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    const auto t = std::chrono::system_clock::to_time_t(now);

    std::tm tm_local = {};
#ifdef _WIN32
    localtime_s(&tm_local, &t);
#else
    localtime_r(&t, &tm_local);
#endif

    return std::format("{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
        tm_local.tm_year + 1900, tm_local.tm_mon + 1, tm_local.tm_mday,
        tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec,
        static_cast<int>(millis.count()));
}

bool read_line_utf8(std::string& line)
{
#ifdef _WIN32
    const HANDLE hInput = GetStdHandle(STD_INPUT_HANDLE);
    DWORD dwMode = 0;
    if (hInput && hInput != INVALID_HANDLE_VALUE && GetConsoleMode(hInput, &dwMode))
    {
        std::wstring wide;
        WCHAR buffer[256];
        for (;;)
        {
            DWORD read{};
            if (!ReadConsoleW(hInput, buffer, ARRAYSIZE(buffer), &read, nullptr) || read == 0)
                return false;
            wide.append(buffer, read);
            if (buffer[read - 1] == L'\n' || buffer[read - 1] == L'\r')
                break;
        }

        const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
        if (bytes <= 0)
            return false;
        line.resize(static_cast<size_t>(bytes));
        if (WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), line.data(), bytes, nullptr, nullptr) <= 0)
            return false;
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
            line.pop_back();
        return true;
    }
#endif
    return static_cast<bool>(std::getline(std::cin, line));
}

#ifdef _WIN32
static UINT g_previous_output_cp = 0;
static std::atomic<bool> g_console_restored{false};
static LPTOP_LEVEL_EXCEPTION_FILTER g_previous_exception_filter = nullptr;

// Restore the output code page exactly once. Deliberately avoids stdio and heap
// allocation: the abort-signal and unhandled-exception paths may run in a
// restricted context. The normal exit path flushes in restore_console_on_exit().
static void restore_console_cp() noexcept
{
    if (g_console_restored.exchange(true))
        return;
    if (g_previous_output_cp != 0)
        SetConsoleOutputCP(g_previous_output_cp);
}

static void restore_console_on_exit()
{
    if (g_console_restored.load(std::memory_order_relaxed))
        return;
    std::fflush(stdout);
    std::fflush(stderr);
    restore_console_cp();
}

static BOOL WINAPI console_ctrl_restore(DWORD ctrl_type)
{
    switch (ctrl_type)
    {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
    case CTRL_CLOSE_EVENT:
    case CTRL_LOGOFF_EVENT:
    case CTRL_SHUTDOWN_EVENT:
        restore_console_on_exit();
        break;
    default:
        break;
    }
    return FALSE;
}

// abort() raises SIGABRT after installing a non-default handler (ggml_abort()
// ends in abort(), and an uncaught exception reaches terminate then abort).
// signal() resets the handler to SIG_DFL before calling it, and abort() still
// terminates afterwards, so restoring the code page here is sufficient.
static void abort_signal_restore(int)
{
    restore_console_cp();
}

// Only invoked for exceptions no frame handled (access violations and other
// terminal faults), so restoring here does not disturb handled C++ exceptions.
static LONG WINAPI unhandled_exception_restore(EXCEPTION_POINTERS* info)
{
    restore_console_cp();
    return g_previous_exception_filter ? g_previous_exception_filter(info)
                                       : EXCEPTION_CONTINUE_SEARCH;
}

int main(int argc, char**)
{
    g_previous_output_cp = GetConsoleOutputCP();
    if (g_previous_output_cp != 0 && g_previous_output_cp != CP_UTF8 &&
        std::atexit(restore_console_on_exit) == 0)
    {
        SetConsoleCtrlHandler(console_ctrl_restore, TRUE);
        std::signal(SIGABRT, abort_signal_restore);
        g_previous_exception_filter = SetUnhandledExceptionFilter(unhandled_exception_restore);
        SetConsoleOutputCP(CP_UTF8);
    }

    for (const DWORD nStdHandle : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE })
    {
        const HANDLE hConsole = GetStdHandle(nStdHandle);
        DWORD dwMode = 0;
        if (hConsole && hConsole != INVALID_HANDLE_VALUE && GetConsoleMode(hConsole, &dwMode))
            SetConsoleMode(hConsole, dwMode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    }

    std::unique_ptr<char[]> block;
    {
        struct local_deleter_t { void operator()(wchar_t** p) { LocalFree(p); } };
        std::unique_ptr<wchar_t*, local_deleter_t> wargv(CommandLineToArgvW(GetCommandLineW(), &argc));
        if (!wargv)
        {
            fprintf(stderr, "Error: CommandLineToArgvW failed (%lu).\n", GetLastError());
            return 1;
        }

        const size_t argv_bytes = (static_cast<size_t>(argc) + 1) * sizeof(char*);
        size_t text_bytes = 0;
        for (int i = 0; i < argc; ++i)
        {
            const int len = WideCharToMultiByte(CP_UTF8, 0, wargv.get()[i], -1, nullptr, 0, nullptr, nullptr);
            if (len <= 0)
            {
                fprintf(stderr, "Error: WideCharToMultiByte failed measuring argument %d (%lu).\n", i, GetLastError());
                return 1;
            }
            text_bytes += static_cast<size_t>(len);
        }

        block.reset(new char[argv_bytes + text_bytes]);
        char** utf8_argv = reinterpret_cast<char**>(block.get());
        char* text = block.get() + argv_bytes;
        char* const text_end = block.get() + argv_bytes + text_bytes;
        for (int i = 0; i < argc; ++i)
        {
            utf8_argv[i] = text;
            const int len = WideCharToMultiByte(CP_UTF8, 0, wargv.get()[i], -1, text, static_cast<int>(text_end - text), nullptr, nullptr);
            if (len <= 0)
            {
                fprintf(stderr, "Error: WideCharToMultiByte failed converting argument %d (%lu).\n", i, GetLastError());
                return 1;
            }
            text += len;
        }
        utf8_argv[argc] = nullptr;
    }

    return tool_entry(argc, reinterpret_cast<char**>(block.get()));
}
#endif
