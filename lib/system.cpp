#include "native.hpp"
#include "vg_native.h"
#include <charconv>
#include <fstream>

namespace fs = std::filesystem;

static std::string utf8(const fs::path& path) {
  auto bytes = path.u8string();
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

extern "C" {
int32_t vg_ext_argumentCount(vg_context* c, int32_t* result) {
  *result = int32_t(c->args.size());
  return 0;
}
int32_t vg_ext_argument(vg_context* c, int32_t index, const char** result) {
  return c->invoke([&] {
    if (size_t(index) >= c->args.size()) throw std::out_of_range("missing argument " + std::to_string(index));
    *result = c->args[index].c_str();
  });
}
int32_t vg_ext_intString(vg_context* c, int32_t value, const char** result) {
  return c->invoke([&] { c->give(result, std::to_string(value)); });
}
int32_t vg_ext_parseInt(vg_context* c, const char* text, int32_t* result) {
  return c->invoke([&] {
    auto end = text + std::strlen(text);
    auto [p, ec] = std::from_chars(text, end, *result);
    if (ec != std::errc{} || p != end) throw std::invalid_argument(std::string("invalid integer ") + text);
  });
}
int32_t vg_ext_startsWith(vg_context*, const char* text, const char* prefix, int32_t* result) {
  *result = std::string_view(text).starts_with(prefix);
  return 0;
}
int32_t vg_ext_fail(vg_context* c, const char* message) {
  return c->invoke([&] { throw std::runtime_error(message); });
}
int32_t vg_ext_platform(vg_context*, const char** result) {
#ifdef _WIN32
  *result = "windows";
#else
  *result = "linux";
#endif
  return 0;
}
int32_t vg_ext_hasWindow(vg_context* c, int32_t* result) {
  *result = c->window;
  return 0;
}
int32_t vg_ext_fileStem(vg_context* c, const char* path, const char** result) {
  return c->invoke([&] { c->give(result, utf8(vg::fromUtf8(path).stem())); });
}
int32_t vg_ext_joinPath(vg_context* c, const char* dir, const char* file, const char** result) {
  return c->invoke([&] { c->give(result, utf8(vg::fromUtf8(dir) / vg::fromUtf8(file))); });
}
int32_t vg_ext_makeDirectory(vg_context* c, const char* path) {
  return c->invoke([&] { fs::create_directories(vg::fromUtf8(path)); });
}
int32_t vg_ext_readText(vg_context* c, const char* path, const char** result) {
  return c->invoke([&] {
    std::ifstream in(vg::fromUtf8(path));
    if (!in) throw std::runtime_error(std::string("Cannot open ") + path);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    if (in.bad() || data.find('\0') != std::string::npos)
      throw std::runtime_error(std::string("Cannot read text from ") + path);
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
int32_t vg_ext_writeText(vg_context* c, const char* path, const char* text) {
  return writeFile(c, path, text, std::ios::trunc);
}
int32_t vg_ext_appendText(vg_context* c, const char* path, const char* text) {
  return writeFile(c, path, text, std::ios::app);
}
}
