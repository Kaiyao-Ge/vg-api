#include "native.hpp"
#include "vg_native.h"
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>

namespace fs = std::filesystem;

static std::string utf8(const fs::path& path) {
  auto bytes = path.u8string();
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

static void checkFloats(const float* a, int32_t n, const char* path) {
  for (int32_t i = 0; i < n; ++i)
    if (!std::isfinite(a[i]))
      throw std::runtime_error(std::string("Nonfinite float in ") + path);
}

extern "C" {
int32_t vg_lib_argumentCount(vg_context* c, int32_t* result) {
  *result = int32_t(c->args.size());
  return 0;
}
int32_t vg_lib_argument(vg_context* c, int32_t index, const char** result) {
  return c->invoke([&] {
    if (size_t(index) >= c->args.size()) throw std::out_of_range("missing argument " + std::to_string(index));
    *result = c->args[index].c_str();
  });
}
int32_t vg_lib_intString(vg_context* c, int32_t value, const char** result) {
  return c->invoke([&] { c->give(result, std::to_string(value)); });
}
int32_t vg_lib_parseInt(vg_context* c, const char* text, int32_t* result) {
  return c->invoke([&] {
    auto end = text + std::strlen(text);
    auto [p, ec] = std::from_chars(text, end, *result);
    if (ec != std::errc{} || p != end) throw std::invalid_argument(std::string("invalid integer ") + text);
  });
}
int32_t vg_lib_startsWith(vg_context*, const char* text, const char* prefix, int32_t* result) {
  *result = std::string_view(text).starts_with(prefix);
  return 0;
}
int32_t vg_lib_fail(vg_context* c, const char* message) {
  return c->invoke([&] { throw std::runtime_error(message); });
}
int32_t vg_lib_platform(vg_context*, const char** result) {
#ifdef _WIN32
  *result = "windows";
#elif defined(__APPLE__)
  *result = "macos";
#else
  *result = "linux";
#endif
  return 0;
}
int32_t vg_lib_hasWindow(vg_context* c, int32_t* result) {
  *result = c->window;
  return 0;
}
int32_t vg_lib_fileStem(vg_context* c, const char* path, const char** result) {
  return c->invoke([&] { c->give(result, utf8(vg::fromUtf8(path).stem())); });
}
int32_t vg_lib_joinPath(vg_context* c, const char* dir, const char* file, const char** result) {
  return c->invoke([&] { c->give(result, utf8(vg::fromUtf8(dir) / vg::fromUtf8(file))); });
}
int32_t vg_lib_makeDirectory(vg_context* c, const char* path) {
  return c->invoke([&] { fs::create_directories(vg::fromUtf8(path)); });
}
int32_t vg_lib_readText(vg_context* c, const char* path, const char** result) {
  return c->invoke([&] {
    // In text mode, Windows would end the file at the first byte 0x1A.
    std::ifstream in(vg::fromUtf8(path), std::ios::binary);
    if (!in) throw std::runtime_error(std::string("Cannot open ") + path);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    if (in.bad() || data.find('\0') != std::string::npos)
      throw std::runtime_error(std::string("Cannot read text from ") + path);
#ifdef _WIN32
    size_t n = 0;
    for (size_t i = 0; i < data.size(); ++i)
      if (data[i] != '\r' || data[i+1] != '\n') data[n++] = data[i];
    data.resize(n);
#endif
    c->give(result, std::move(data));
  });
}
static int32_t writeFile(vg_context* c, const char* path, const char* text, std::ios::openmode mode) {
  return c->invoke([&] {
    std::ofstream out(vg::fromUtf8(path), mode);
    out << text;
    out.close();
    if (!out) throw std::runtime_error(std::string("Cannot write ") + path);
  });
}
int32_t vg_lib_writeText(vg_context* c, const char* path, const char* text) {
  return writeFile(c, path, text, std::ios::trunc);
}
int32_t vg_lib_appendText(vg_context* c, const char* path, const char* text) {
  return writeFile(c, path, text, std::ios::app);
}

static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
int32_t vg_lib_floatCount(vg_context* c, const char* path, int32_t* result) {
  return c->invoke([&] {
    auto bytes = fs::file_size(vg::fromUtf8(path));
    if (bytes % 4 || bytes / 4 > INT32_MAX)
      throw std::runtime_error(std::string("Invalid float file length: ") + path);
    *result = int32_t(bytes / 4);
  });
}
int32_t vg_lib_readFloats(vg_context* c, const char* path, float* a, int32_t n) {
  return c->invoke([&] {
    std::ifstream in(vg::fromUtf8(path), std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(a), std::streamsize(n)*4) || in.peek() != EOF || in.bad())
      throw std::runtime_error(std::string("Cannot read exact float count from ") + path);
    checkFloats(a,n,path);
  });
}
static int32_t saveFloats(vg_context* c, const char* path, const float* a, int32_t n, std::ios::openmode mode) {
  return c->invoke([&] {
    checkFloats(a,n,path);
    std::ofstream out(vg::fromUtf8(path), std::ios::binary | mode);
    out.write(reinterpret_cast<const char*>(a), std::streamsize(n)*4);
    out.close();
    if (!out) throw std::runtime_error(std::string("Cannot write ") + path);
  });
}
int32_t vg_lib_writeFloats(vg_context* c, const char* path, const float* a, int32_t n) {
  return saveFloats(c,path,a,n,std::ios::trunc);
}
int32_t vg_lib_appendFloats(vg_context* c, const char* path, const float* a, int32_t n) {
  return saveFloats(c,path,a,n,std::ios::app);
}
int32_t vg_lib_replaceFloats(vg_context* c, const char* path, const float* a, int32_t n) {
  return c->invoke([&] {
    checkFloats(a,n,path);
    const auto dest = vg::fromUtf8(path);
    auto temp = dest;
    temp += ".tmp." + std::to_string(std::random_device{}());
    // Exclusive creation also protects existing links. Only remove a file we created.
#ifdef _WIN32
    auto file = _wfopen(temp.c_str(), L"wbx");
#else
    auto file = std::fopen(temp.c_str(), "wbx");
#endif
    if (!file) throw std::runtime_error(std::string("Cannot create temporary file for ") + path);
    const bool written = !n || (std::fwrite(a, sizeof(float), n, file) == size_t(n) && !std::ferror(file));
    std::error_code ec;
    if (std::fclose(file) == 0 && written) {
      fs::rename(temp, dest, ec);
      if (!ec) return;
    }
    fs::remove(temp, ec);
    throw std::runtime_error(std::string("Cannot replace ") + path);
  });
}
}
