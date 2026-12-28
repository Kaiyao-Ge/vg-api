#pragma once
// The passes in their order, from the source of a program to its products.
#include <filesystem>
#include <map>

#include "ir.hpp"

namespace vg {
using Overlay = std::map<std::filesystem::path, std::string>;  // Keys are resolved paths.
struct Options {
  std::filesystem::path source = {};
  std::vector<std::string> exports = {};
  bool fuse = true, reference = false;
  std::string target = "vulkan";
  std::filesystem::path library = {};  // The folder lib/ of VG.
  std::filesystem::path samples = {};  // Meshes that come with VG.
  const Overlay* overlay = nullptr;
  std::vector<std::filesystem::path>* dependencies = nullptr;
  struct TokenCache* cache = nullptr;
  std::string* nativeHeader = nullptr;  // Optional output for the user's C or C++ compiler.
};

// The pass after which compile() stops, for `vg emit --after`.
enum class Place { Typed, Access, Streams, Logical, Target, Plan };
constexpr string_view PLACES[]{"typed", "access", "streams", "logical", "target", "plan"};
std::optional<Place> placeNamed(string_view name);

// Runs the passes up to and including `end` and returns the program.
Program compile(string_view source, Place end, const Options& options);
// Declaration-only input is sufficient. No module, entry point or back end required.
std::map<std::string, std::string> nativeFiles(string_view source, const Options& options);
// The files that a launcher or a C++ program needs. The CPU functions are LLVM text.
std::map<std::string, std::string> products(Program& program, const Options& options);
}
