#include "backend.hpp"
#include <fstream>
#include <iostream>

static void save(uint32_t width, uint32_t height, std::span<const unsigned char> rgba) {
  std::ofstream out("frame.rgba", std::ios::binary);
  out.write(reinterpret_cast<const char*>(&width), 4);
  out.write(reinterpret_cast<const char*>(&height), 4);
  out.write(reinterpret_cast<const char*>(rgba.data()), rgba.size());
  out.close();
  if (!out)
    throw std::runtime_error("Cannot write frame.rgba");
}

int main(int argc, char** argv) try {
  if (argc != 4 && argc != 5)
    throw std::runtime_error("Run demo.py to compile a .vg file first");
  std::string mode = argv[2];
  vg::execute(".", {.device = argv[1], .storage = argc == 5 ? argv[4] : "mapped",
                    .mode = mode == "compute" ? vg::Mode::Compute :
                            mode == "window" ? vg::Mode::Window : vg::Mode::Offscreen,
                    .frames = std::stoul(argv[3]), .report = true, .onImage = save}, runProgram);
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
