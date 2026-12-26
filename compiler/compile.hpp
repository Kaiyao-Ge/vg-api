#pragma once
// The passes in their order, from the source of a program to its products.
#include <filesystem>
#include <map>

#include "ir.hpp"

namespace vg {
struct Options {
  std::filesystem::path source = {};
  std::vector<std::string> exports = {};
  bool fuse = true, reference = false;
  std::string target = "vulkan";
  std::filesystem::path library = {};  // The folder lib/ of VG.
  std::filesystem::path samples = {};  // Meshes that come with VG.
};

// The pass after which compile() stops, for `vg emit --after`.
enum class Place { Typed, Access, Streams, Logical, Target, Plan };
constexpr string_view PLACES[]{"typed", "access", "streams", "logical", "target", "plan"};
std::optional<Place> placeNamed(string_view name);

// Runs the passes up to and including `end` and returns the program.
Program compile(string_view source, Place end, const Options& options);
// The files that a launcher or a C++ program needs. The CPU functions are LLVM text.
std::map<std::string, std::string> products(Program& program, const Options& options);
}
