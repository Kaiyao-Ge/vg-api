#include "backend.hpp"
#include <iostream>

int main(int argc, char** argv) try {
  if (argc != 4)
    throw std::runtime_error("Run demo.py to compile a .vg file first");
  vg::execute(".", {.device = argv[1], .storage = argv[3], .mode = vg::Mode::Compute,
                    .frames = std::stoul(argv[2]), .report = true}, runProgram);
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
