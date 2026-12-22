#include "native.hpp"
#include "host.hpp"
#ifdef VG_AOT
extern "C" const int usesArguments;
constexpr auto defaultMode = vg::Mode::Compute;
void runNative(Frames&, vg_context&);
#else
#include "vg_native.h"
#include "app.hpp"
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

#ifdef VG_PNG
void savePreview(const fs::path&, uint32_t, uint32_t, std::span<const unsigned char>);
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
  vg_context context;
  vg::Options options{.device="", .storage="auto", .mode=defaultMode, .report=true};
  for (int i = 1; i < argc; ++i) {
    auto arg = argument(i);
    auto value = [&] {
      if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
      return argument(i);
    };
    if (arg == "--device") options.device = value();
    else if (arg == "--storage") options.storage = value();
    else if (arg == "--headless") {
      if (options.mode == vg::Mode::Window) options.mode = vg::Mode::Offscreen;
    } else if (!usesArguments && arg == "--frames") {
      auto frames = std::stoi(value());
      if (frames < 1) throw std::invalid_argument("Expected a positive frame count");
      options.frames = size_t(frames);
    } else context.args.push_back(std::move(arg));
  }
  context.window = options.mode == vg::Mode::Window;
  options.input = &context.input;
  if (!usesArguments && !context.window && !options.frames) options.frames = 1;
#ifdef VG_PNG
  options.onImage = [&](auto w, auto h, auto pixels) {
    savePreview(vg::fromUtf8(context.preview.empty() ? "preview.png" : context.preview), w, h, pixels);
  };
#endif
  vg::execute(exe.parent_path() / "resources", options, [&](Frames& frames) {
#ifdef VG_AOT
    runNative(frames, context);
#else
    Program app{{frames}, context};
    app.vgInit();
    app.main();
#endif
  });
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
