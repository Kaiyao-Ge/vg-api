#include "aot.hpp"
#include "loader.hpp"
#include <charconv>
#include <cstdio>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace fs = std::filesystem;

extern "C" int32_t vg_error(vg_context*, const char*);
void savePreview(const fs::path&, uint32_t, uint32_t, std::span<const unsigned char>);

#define LIB(name) extern "C" void name();
#include "symbols.def"
static fs::path resources;

// The user's functions come from the library beside the program, those of lib/ from the launcher.
static void* find(const std::string& name) {
#define LIB(name) {#name, reinterpret_cast<void*>(&name)},
  static const std::map<std::string, void*> known{
#include "symbols.def"
  };
  if (!name.starts_with("vg_ext_")) {
    auto it = known.find(name);
    return it == known.end() ? nullptr : it->second;
  }
#ifdef _WIN32
  static const auto library = LoadLibraryW((resources / "native.dll").c_str());
  auto symbol = [](const char* s) { return library ? reinterpret_cast<void*>(GetProcAddress(library, s)) : nullptr; };
#else
  static const auto library = dlopen((resources / "native.so").c_str(), RTLD_NOW);
  auto symbol = [](const char* s) { return library ? dlsym(library, s) : nullptr; };
#endif
  if (auto report = static_cast<decltype(&vg_error)*>(symbol("vg_report"))) *report = vg_error;
  return symbol(name.c_str());
}

// For the tests, which compare pixels.
static void saveRaw(uint32_t width, uint32_t height, std::span<const unsigned char> rgba) {
  std::ofstream out("frame.rgba", std::ios::binary);
  out.write(reinterpret_cast<const char*>(&width), 4);
  out.write(reinterpret_cast<const char*>(&height), 4);
  out.write(reinterpret_cast<const char*>(rgba.data()), std::streamsize(rgba.size()));
  out.close();
  if (!out) throw std::runtime_error("Cannot write frame.rgba");
}

#ifdef __MINGW32__
// Otherwise its C library replaces an argument like *.txt with the names of files.
extern "C" {
int _dowildcard = 0;
}
#endif

// Locate the compiled resources beside the executable, independent of the caller's cwd.
#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
  std::wstring path(32768, L'\0');
  auto n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!n || n == path.size()) throw std::runtime_error("Cannot locate application");
  fs::path exe(path.substr(0, n));
  auto argument = [&](int i) {
    auto bytes = fs::path(argv[i]).u8string();
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  };
#else
int main(int argc, char** argv) try {
  auto exe = fs::read_symlink("/proc/self/exe");
  auto argument = [&](int i) { return std::string(argv[i]); };
#endif
  // The tests run the launcher itself on the files in one folder. A finished program has its own.
  const bool raw = argc > 2 && argument(1) == "--raw" && !fs::exists(exe.parent_path() / "resources");
  resources = raw ? vg::fromUtf8(argument(2)) : exe.parent_path() / "resources";
  const auto code = vg::load(resources, find);
  const bool usesArguments = *code->get<const int*>("usesArguments");
  const auto defaultMode = vg::Mode(*code->get<const int*>("defaultMode"));
  vg_context context;
  vg::Options options{.device="", .storage="auto", .mode=defaultMode, .report=true};
  for (int i = raw ? 3 : 1; i < argc; ++i) {
    auto arg = argument(i);
    auto value = [&] {
      if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
      return argument(i);
    };
    if (arg == "--device") options.device = value();
    else if (arg == "--storage") options.storage = value();
    else if (!usesArguments && arg == "--size") {
      int w = 0, h = 0, end = 0;
      const auto size = value();
      if (std::sscanf(size.c_str(), "%5dx%5d%n", &w, &h, &end) != 2 || size_t(end) != size.size() || w < 1 || h < 1)
        throw std::invalid_argument("Expected --size WIDTHxHEIGHT");
      options.width = context.own.width = w;
      options.height = context.own.height = h;
    } else if (arg == "--headless") {
      if (options.mode == vg::Mode::Window) options.mode = vg::Mode::Offscreen;
    } else if (!usesArguments && arg == "--frames") {
      const auto text = value();
      const auto end = text.data() + text.size();
      int frames = 0;
      if (std::from_chars(text.data(), end, frames) != std::from_chars_result{end, std::errc{}} || frames < 1)
        throw std::invalid_argument("--frames expects a positive frame count, got " + text);
      options.frames = size_t(frames);
    } else if (usesArguments) context.args.push_back(std::move(arg));
    else throw std::invalid_argument("This program takes no argument " + arg);
  }
  if (!usesArguments && options.mode != vg::Mode::Window && !options.frames) options.frames = 1;
  options.onImage = [&](auto w, auto h, auto pixels) {
    savePreview(vg::fromUtf8(context.preview.empty() ? "preview.png" : context.preview), w, h, pixels);
  };
  if (raw) options.onImage = saveRaw;
  vg::execute(resources, context.connect(options), [&](Frames& frames) { vg::Program(*code, frames, context); });
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
