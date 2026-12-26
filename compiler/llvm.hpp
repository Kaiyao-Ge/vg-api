#pragma once
// LLVM turns the text of the CPU functions into an object file.
#include <filesystem>
#include <string>

namespace vg {
// The folder holds LLVM 22.1 with the C interface of llvmlite.
std::string objectFile(const std::string& text, const std::filesystem::path& folder);
}
