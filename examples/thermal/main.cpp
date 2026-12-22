// The C++ application owns files, feedback and the loop. No GPU API is needed here.
#include "vg_module.hpp"
#include <png.h>
#include <fstream>

namespace fs = std::filesystem;

struct Plate {
  int w, h;
  std::vector<int> field;
};

Plate load(const fs::path& path) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_file(&image, path.string().c_str()))
    throw std::runtime_error(path.string() + ": " + image.message);
  // Keep the squared distances and row sums inside the VG signed integer range.
  if (image.width > 16384 || image.height > 16384) {
    png_image_free(&image);
    throw std::runtime_error("Image dimensions exceed 16384");
  }
  image.format = PNG_FORMAT_RGBA;
  std::vector<unsigned char> rgba(PNG_IMAGE_SIZE(image));
  if (!png_image_finish_read(&image, nullptr, rgba.data(), 0, nullptr))
    throw std::runtime_error(path.string() + ": " + image.message);
  Plate a{int(image.width), int(image.height), {}};
  a.field.reserve(a.w*a.h);
  for (size_t i = 0; i < rgba.size(); i += 4) {
    auto p = rgba.data()+i;
    int grey = (54*p[0] + 183*p[1] + 19*p[2] + 128)/256;
    a.field.push_back(grey*257*p[3]/255);
  }
  return a;
}

// Save exact 16-bit temperatures independently of the display palette.
void save(const fs::path& path, int w, int h, const std::vector<int>& field) {
  std::ofstream out(path, std::ios::binary);
  out << "P5\n" << w << " " << h << "\n65535\n";
  for (int value : field) {
    out.put(char(value >> 8));
    out.put(char(value & 255));
  }
  out.close();
  if (!out)
    throw std::runtime_error("Cannot write " + path.string());
}

template<class Module>
constexpr bool hasDisplay = requires(Module& m, std::vector<int>& field) { m.display(field, 1, 0, 0, 1); };

int main(int argc, char** argv) try {
  constexpr bool draw = hasDisplay<vg::Module>;
  vg::Options options{.device="", .storage="auto", .mode=draw ? vg::Mode::Window : vg::Mode::Compute, .report=true};
  fs::path out = "thermal-output";
  std::vector<fs::path> inputs;
  int frames = 0;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto value = [&]() {
      if (++i == argc)
        throw std::invalid_argument("Missing value for " + arg);
      return argv[i];
    };
    if (arg == "--device") options.device = value();
    else if (arg == "--storage") options.storage = value();
    else if (arg == "--out") out = value();
    else if (arg == "--headless") { if (draw) options.mode = vg::Mode::Offscreen; }
    else if (arg == "--frames") {
      frames = std::stoi(value());
      if (frames < 1)
        throw std::invalid_argument("Expected a positive frame count");
    } else if (arg.starts_with("--")) throw std::invalid_argument("Unknown option " + arg);
    else inputs.emplace_back(arg);
  }
  if (inputs.empty())
    throw std::invalid_argument("Usage: thermal input.png [...] [--headless] [--frames N] [--out DIR]");
  if (!frames && (inputs.size() > 1 || options.mode != vg::Mode::Window))
    frames = 90;
  fs::create_directories(out);
  options.onImage = [&](uint32_t w, uint32_t h, std::span<const unsigned char> rgba) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = w;
    image.height = h;
    image.format = PNG_FORMAT_RGBA;
    if (!png_image_write_to_file(&image, (out/"preview.png").string().c_str(), 0, rgba.data(), 0, nullptr))
      throw std::runtime_error(image.message);
  };

  std::ofstream trace;
  if (!draw) {
    trace.exceptions(std::ios::badbit | std::ios::failbit);
    trace.open(out/"feedback.csv");
    trace << "input,frame,mean,power\n";
  }
  vg::run(options, [&](auto& sim) {
    int input = 0;
    for (const auto& path : inputs) {
      ++input;
      auto [w,h,pixels] = load(path);
      auto field = sim.array(pixels);
      auto temp = sim.template array<int>(pixels.size());
      int radius = std::clamp(std::min(w,h)/18, 1, 128);
      int power = 55000, mean = 0, frame = 0;
      while ((!frames || frame < frames) && sim.nextFrame()) {
        int x = (w-1)*(90-std::abs((frame+15)%180-90))/90;
        int y = (h-1)*(60-std::abs((frame+30)%120-60))/60;
        mean = sim.measure(field, w, y);
        int demand = std::clamp(49000 + 2*(18000-mean), 24000, 65535);
        power = (3*power + demand)/4;
        sim.advance(field, temp, w, x, y, radius, power);
        if constexpr (draw) sim.display(field, w, x, y, radius);
        else trace << input << ',' << frame+1 << ',' << mean << ',' << power << '\n';
        ++frame;
      }
      save(out/(path.stem().string()+".pgm"), w, h, sim.values(field));
      std::cout << path.string() << " " << w << "x" << h << " steps=" << frame
                << " mean=" << mean << " power=" << power << '\n';
      if (frame < frames)
        break;
    }
  });
  if (!draw) trace.close();
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
