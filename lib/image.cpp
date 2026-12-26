#include "native.hpp"
#include "vg_native.h"
#include <png.h>
#include <cstdio>
#include <fstream>

namespace {
struct Image {
  png_image info{};
  Image() { info.version = PNG_IMAGE_VERSION; }
  ~Image() { png_image_free(&info); }
  Image(const Image&) = delete;
  Image& operator=(const Image&) = delete;
};

auto openImage(const std::filesystem::path& path, bool write) {
#ifdef _WIN32
  auto f = _wfopen(path.c_str(), write ? L"wb" : L"rb");
#else
  auto f = std::fopen(path.c_str(), write ? "wb" : "rb");
#endif
  if (!f) throw std::runtime_error("Cannot open file");
  auto close = [](FILE* file) { std::fclose(file); };
  return std::unique_ptr<FILE, decltype(close)>(f);
}

void decode(const char* path, auto body) {
  try {
    auto file = openImage(vg::fromUtf8(path), false);
    Image image;
    auto& png = image.info;
    if (!png_image_begin_read_from_stdio(&png, file.get()))
      throw std::runtime_error(png.message);
    body(png);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string(path) + ": " + e.what());
  }
}
}  // namespace

void savePreview(const std::filesystem::path& path, uint32_t w, uint32_t h, std::span<const unsigned char> pixels);

extern "C" {
int32_t vg_ext_pngSize(vg_context* c, const char* path, int32_t* shape, int32_t n) {
  return c->invoke([&] {
    if (n != 2) throw std::invalid_argument("Expected [width, height]");
    decode(path, [&](auto& png) {
      shape[0] = int32_t(png.width);
      shape[1] = int32_t(png.height);
    });
  });
}

int32_t vg_ext_readPng(vg_context* c, const char* path, int32_t w, int32_t h, int32_t* out, int32_t n) {
  return c->invoke([&] {
    decode(path, [&](auto& png) {
      if (int32_t(png.width) != w || int32_t(png.height) != h || int64_t(w)*h != n/4 || n%4)
        throw std::invalid_argument("Unexpected PNG dimensions or RGBA length");
      png.format = PNG_FORMAT_RGBA;
      png.flags |= PNG_IMAGE_FLAG_16BIT_sRGB;  // Otherwise 16 bits mean linear light.
      std::vector<unsigned char> bytes(n);
      if (!png_image_finish_read(&png, nullptr, bytes.data(), 0, nullptr))
        throw std::runtime_error(png.message);
      std::copy(bytes.begin(), bytes.end(), out);
    });
  });
}

int32_t vg_ext_storePng(vg_context* c, const char* path, int32_t w, int32_t h, const int32_t* rgba, int32_t n) {
  return c->invoke([&] {
    if (w <= 0 || h <= 0 || int64_t(w)*h != n/4 || n%4)
      throw std::invalid_argument("Unexpected PNG dimensions or RGBA length");
    savePreview(vg::fromUtf8(path), uint32_t(w), uint32_t(h), std::vector<unsigned char>(rgba, rgba+n));
  });
}

int32_t vg_ext_writePgm(vg_context* c, const char* path, int32_t w, int32_t h, const int32_t* pixels, int32_t n) {
  return c->invoke([&] {
    if (w <= 0 || h <= 0 || int64_t(w)*h != n)
      throw std::invalid_argument("Unexpected PGM dimensions or pixel count");
    std::ofstream out(vg::fromUtf8(path), std::ios::binary);
    out << "P5\n" << w << " " << h << "\n65535\n";
    for (int i=0; i<n; ++i) {
      out.put(char(pixels[i] >> 8));
      out.put(char(pixels[i] & 255));
    }
    out.close();
    if (!out) throw std::runtime_error(std::string("Cannot write ") + path);
  });
}

int32_t vg_ext_previewPath(vg_context* c, const char* path) {
  return c->invoke([&] { c->preview = path; });
}
}

void savePreview(const std::filesystem::path& path, uint32_t w, uint32_t h, std::span<const unsigned char> pixels) {
  auto file = openImage(path, true);
  Image image;
  auto& png = image.info;
  png.width = w;
  png.height = h;
  png.format = PNG_FORMAT_RGBA;
  if (!png_image_write_to_stdio(&png, file.get(), 0, pixels.data(), 0, nullptr) || std::fflush(file.get()))
    throw std::runtime_error(std::string("Cannot write PNG: ") + png.message);
}
