#pragma once
// LLVM turns the text of the CPU functions into an object file.
#include <filesystem>
#include <string>

namespace vg {
// The folder holds the LLVM 22.1 shared library with its C interface.
std::string objectFile(const std::string& text, const std::filesystem::path& folder);
}
