#include "launcher.hpp"
#include "aot.hpp"
#include "platform.hpp"
#include "vg_native.h"
#include <charconv>
#include <cstdio>
#include <fstream>
#include <map>
#include <optional>

namespace fs = std::filesystem;

void savePreview(const fs::path&, uint32_t, uint32_t, std::span<const unsigned char>);

// Bind once per launch so a resident process can release both libraries between runs.
static void bindImports(vg::ObjectCode& code, std::optional<vg::Library>& native, const fs::path& resources) {
  static const std::map<std::string, void*> known{
#define VG_NATIVE(name) {#name, reinterpret_cast<void*>(&name)},
#include "vg_native.def"
#undef VG_NATIVE
  };
  for (size_t i = 0; i < code.image.importCount; ++i) {
    const char* name = code.image.imports[i];
    if (std::string_view(name).starts_with("vg_ext_")) {
      if (!native) {
        native.emplace(resources / vg::nativeName);
        *static_cast<decltype(&vg_error)*>(native->require("vg_report")) = vg_error;
      }
      code.imports.push_back(native->require(name));
    } else {
      auto it = known.find(name);
      if (it == known.end()) throw std::runtime_error(std::string("Unknown VG service ") + name);
      code.imports.push_back(it->second);
    }
  }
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

void launch(const std::vector<std::string>& arguments, const Execute& execute) {
  // The tests run the launcher itself on the files in one folder. A finished program has its own.
  const auto beside = vg::executable().parent_path() / "resources";
  const bool raw = arguments.size() > 1 && arguments[0] == "--raw" && !fs::exists(beside);
  const auto resources = raw ? vg::fromUtf8(arguments[1]) : beside;
  std::optional<vg::Library> native;
  vg::ObjectCode code(resources);
  bindImports(code, native, resources);
  const bool usesArguments = code.image.usesArguments;
  const auto defaultMode = vg::Mode(code.image.defaultMode);
  vg_context context;
  vg::Options options{.device="", .storage="auto", .mode=defaultMode, .report=true};
  for (size_t i = raw ? 2 : 0; i < arguments.size(); ++i) {
    const auto& arg = arguments[i];
    auto value = [&] {
      if (++i == arguments.size()) throw std::invalid_argument("Missing value for " + arg);
      return arguments[i];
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
    } else if (usesArguments) context.args.push_back(arg);
    else throw std::invalid_argument("This program takes no argument " + arg);
  }
  if (!usesArguments && options.mode != vg::Mode::Window && !options.frames) options.frames = 1;
  bool saved = false;
  options.onImage = [&](auto w, auto h, auto pixels) {
    savePreview(vg::fromUtf8(context.preview.empty() ? "preview.png" : context.preview), w, h, pixels);
    saved = true;
  };
  if (raw) options.onImage = saveRaw;
  execute(resources, context.connect(options), [&](Frames& frames) { vg::Program(code, frames, context); });
  if (!raw && options.mode != vg::Mode::Window && !saved && !context.preview.empty())
    std::fprintf(stderr, "No image presented. Did not write %s\n", context.preview.c_str());
}
