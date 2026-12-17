#pragma once

#include <utility>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

#ifdef _WIN32
std::wstring utf8_to_wstr(const char* utf8);
#endif

// Returns the value of an environment variable as UTF-8, or std::nullopt when
// the variable is not set. On Windows the wide environment is read so non-ASCII
// values stay valid UTF-8.
std::optional<std::string> get_env_var(std::string_view name);

// Returns a thread-safe textual description of an errno value.
std::string format_error(int errnum);

inline
std::ifstream open_ifstream_utf8(const char* path, std::ios::openmode mode = std::ios::binary)
{
#ifdef _WIN32
    return std::ifstream(utf8_to_wstr(path).c_str(), mode);
#else
    return std::ifstream(path, mode);
#endif
}

inline
std::ofstream open_ofstream_utf8(const char* path, std::ios::openmode mode = std::ios::binary | std::ios::trunc)
{
#ifdef _WIN32
    return std::ofstream(utf8_to_wstr(path).c_str(), mode);
#else
    return std::ofstream(path, mode);
#endif
}

#define COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN 4096
#define STRINGIFY(x) #x
#define EXPAND_AND_STRINGIFY(x) STRINGIFY(x)
#define COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN_STR EXPAND_AND_STRINGIFY(COSYVOICE_DEFAULT_LLM_MAX_SEQ_LEN)

class file_mmap
{
public:
    file_mmap() noexcept;
    file_mmap(const char* filename);
    file_mmap(file_mmap&& other) noexcept;
    ~file_mmap() noexcept;

    file_mmap(const file_mmap&) = delete;
    file_mmap& operator=(const file_mmap&) = delete;

    file_mmap& operator=(file_mmap&& other) noexcept
    {
        if (this != &other)
        {
            this->~file_mmap();
            new(this) file_mmap(std::move(other));
        }
        return *this;
    }

    operator bool() const;
    const void* data() const { return data_; }
    size_t size() const { return size_; }
private:
    void* data_;
    size_t size_;

#ifdef _WIN32
    void* hFile;
    void* hFileMapping;
#else
    int fd;
#endif
};
