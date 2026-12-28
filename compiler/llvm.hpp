#pragma once
// LLVM turns the text of the CPU functions into an object file.
#include <filesystem>
#include <string>

namespace vg {
std::string hostTriple();
std::string hostLayout();
// The folder holds the LLVM shared library with its C interface.
std::string objectFile(const std::string& text, const std::filesystem::path& folder);
}
