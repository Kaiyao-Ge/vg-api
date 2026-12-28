#pragma once
// Paths and dynamic libraries shared by the compiler, launchers and C++ hosts.
#include <filesystem>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace vg {
#ifdef _WIN32
inline constexpr auto programName = "app.dll", nativeName = "native.dll";
#elif defined(__APPLE__)
inline constexpr auto programName = "app.dylib", nativeName = "native.dylib";
#else
inline constexpr auto programName = "app.so", nativeName = "native.so";
#endif

inline std::filesystem::path executable() {
#ifdef _WIN32
  std::wstring path(32768, L'\0');
  auto n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!n || n == path.size()) throw std::runtime_error("Cannot locate application");
  return path.substr(0, n);
#elif defined(__APPLE__)
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string path(size, '\0');
  if (_NSGetExecutablePath(path.data(), &size)) throw std::runtime_error("Cannot locate application");
  return std::filesystem::canonical(path.c_str());
#else
  return std::filesystem::read_symlink("/proc/self/exe");
#endif
}

class Library {
  std::filesystem::path path;
  std::string name() const {
    const auto bytes = path.generic_u8string();
    return {bytes.begin(), bytes.end()};
  }
#ifdef _WIN32
  HMODULE handle;
#else
  void* handle;
#endif
public:
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
#ifdef _WIN32
  explicit Library(const std::filesystem::path& file) : path(absolute(file)),
      handle(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
    if (!handle) {
      const auto error = GetLastError();
      throw std::runtime_error("Cannot load " + name() + " (Windows error " + std::to_string(error) + ")");
    }
  }
  ~Library() { FreeLibrary(handle); }
  void* find(const char* symbol) const { return reinterpret_cast<void*>(GetProcAddress(handle, symbol)); }
#else
  explicit Library(const std::filesystem::path& file) : path(absolute(file)),
      handle(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)) {
    if (!handle) throw std::runtime_error("Cannot load " + name() + ": " + dlerror());
  }
  ~Library() { dlclose(handle); }
  void* find(const char* symbol) const { return dlsym(handle, symbol); }
#endif
  void* require(const char* symbol) const {
    if (auto address = find(symbol)) return address;
    throw std::runtime_error(name() + " has no symbol " + symbol);
  }
};
}
