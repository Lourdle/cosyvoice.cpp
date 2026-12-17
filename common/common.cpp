#include "common.h"

#ifdef _WIN32
    #define NOMINMAX
    #include <Windows.h>
    #include <cstdlib>
    #include <cstring>
#else
    #include <cstdlib>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
    #include <fcntl.h>
#endif

#include <system_error>

std::optional<std::string> get_env_var(std::string_view name)
{
#ifdef _WIN32
    const std::wstring wide_name = utf8_to_wstr(std::string(name).c_str());
    wchar_t* buffer = nullptr;
    size_t buffer_size = 0;
    const errno_t err = _wdupenv_s(&buffer, &buffer_size, wide_name.c_str());
    if (err != 0 || !buffer)
    {
        std::free(buffer);
        return std::nullopt;
    }

    const int utf8_len = WideCharToMultiByte(CP_UTF8, 0, buffer, -1, nullptr, 0, nullptr, nullptr);
    if (utf8_len <= 0)
    {
        std::free(buffer);
        return std::nullopt;
    }
    std::string value(static_cast<size_t>(utf8_len), '\0');
    const int written = WideCharToMultiByte(CP_UTF8, 0, buffer, -1, value.data(), utf8_len, nullptr, nullptr);
    std::free(buffer);
    if (written != utf8_len)
        return std::nullopt;
    value.resize(static_cast<size_t>(utf8_len - 1));
    return value;
#else
    const std::string key(name);
    const char* value = std::getenv(key.c_str());
    if (!value)
        return std::nullopt;
    return std::string(value);
#endif
}

std::string format_error(int errnum)
{
    return std::error_code(errnum, std::generic_category()).message();
}

#ifdef _WIN32
std::wstring utf8_to_wstr(const char* utf8)
{
    int len = static_cast<int>(strlen(utf8));
    const int wide_len = MultiByteToWideChar(CP_UTF8, 0, utf8, len, nullptr, 0);
    if (wide_len <= 0)
        return std::wstring(utf8, utf8 + len);

    std::wstring wide(static_cast<size_t>(wide_len), L'\0');
    if (MultiByteToWideChar(CP_UTF8, 0, utf8, len, &wide[0], wide_len) <= 0)
        return std::wstring(utf8, utf8 + len);

    return wide;
}

file_mmap::file_mmap() noexcept : data_(nullptr), size_(0), hFile(INVALID_HANDLE_VALUE), hFileMapping(nullptr) {}

file_mmap::file_mmap(const char* pFileName) : data_(nullptr),
hFile(CreateFileW(utf8_to_wstr(pFileName).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)),
hFileMapping(nullptr)
{
    if (hFile != INVALID_HANDLE_VALUE)
    {
        LARGE_INTEGER FileSize;
        if (GetFileSizeEx(hFile, &FileSize))
        {
            size_ = static_cast<size_t>(FileSize.QuadPart);
            hFileMapping = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (hFileMapping)
                data_ = MapViewOfFile(hFileMapping, FILE_MAP_READ, 0, 0, 0);
        }
    }
}

file_mmap::file_mmap(file_mmap&& other) noexcept : data_(other.data_), size_(other.size_), hFile(other.hFile), hFileMapping(other.hFileMapping)
{
    other.data_ = nullptr;
    other.size_ = 0;
    other.hFile = INVALID_HANDLE_VALUE;
    other.hFileMapping = nullptr;
}

file_mmap::~file_mmap() noexcept
{
    if (data_)
        UnmapViewOfFile(data_);
    if (hFileMapping)
        CloseHandle(hFileMapping);
    if (hFile != INVALID_HANDLE_VALUE)
        CloseHandle(hFile);
}

file_mmap::operator bool() const
{
    return data_;
}

#else

file_mmap::file_mmap() noexcept : data_(MAP_FAILED), size_(0), fd(-1) {}

file_mmap::file_mmap(const char* path) : data_(MAP_FAILED), fd(open(path, O_RDONLY))
{
    if (fd >= 0)
    {
        struct stat st;
        if (fstat(fd, &st) == 0)
        {
            size_ = static_cast<size_t>(st.st_size);
            data_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        }
    }
}

file_mmap::file_mmap(file_mmap&& other) noexcept : data_(other.data_), size_(other.size_), fd(other.fd)
{
    other.data_ = MAP_FAILED;
    other.size_ = 0;
    other.fd = -1;
}

file_mmap::~file_mmap() noexcept
{
    if (data_ != MAP_FAILED)
        munmap(data_, size_);
    if (fd >= 0)
        close(fd);
}

file_mmap::operator bool() const
{
    return data_ != MAP_FAILED;
}
#endif
