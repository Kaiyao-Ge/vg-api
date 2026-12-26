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

// Where a program can be between two passes. The compiler can continue from the text at `typed`, `logical` and `plan`.
enum class Place { Source, Tokens, Parse, Typed, Access, Streams, Logical, Target, Plan };
constexpr string_view PLACES[]{"source", "tokens", "parse", "typed", "access", "streams", "logical", "target", "plan"};
std::optional<Place> placeNamed(string_view name);

// The input is a source or the text of a program at `start`. The end is `typed` or later.
Program compile(string_view input, Place start, Place end, const Options& options);
// The text of the program at `end`.
std::string emit(string_view input, Place start, Place end, const Options& options);
// The files that a launcher or a C++ program needs. The CPU functions are LLVM text.
std::map<std::string, std::string> products(Program& program, const Options& options);
}
