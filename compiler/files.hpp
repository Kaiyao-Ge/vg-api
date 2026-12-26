#pragma once
// Files, other programs, and the folders of finished programs.
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace vg {
std::string utf8(const std::filesystem::path& path);
std::filesystem::path fromUtf8(std::string_view text);
// The absolute path without links. What exists gets its real name.
std::filesystem::path resolved(const std::filesystem::path& path);
std::string contents(const std::filesystem::path& path);
void save(const std::filesystem::path& path, std::string_view data);

// Names with their data. The program itself comes first.
using Files = std::vector<std::pair<std::string, std::string>>;
// Write files into a folder. Only the files that an earlier build of the same owner listed are replaced.
void publish(const Files& files, const std::filesystem::path& out, const std::string& owner);

// Start a program and wait for its exit code. After a signal the code is negative.
int64_t start(const std::vector<std::filesystem::path>& command);
// Where the system finds a program, or an empty path.
std::filesystem::path which(const std::string& name);
// This program.
std::filesystem::path executable();
}
