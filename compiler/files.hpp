#pragma once
// Files, other programs, and the folders of finished programs.
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace vg {
std::string utf8(const std::filesystem::path& path);
std::filesystem::path fromUtf8(std::string_view text);
// The absolute path with links resolved. The part that exists gets its name in the file system.
std::filesystem::path resolved(const std::filesystem::path& path);
std::string contents(const std::filesystem::path& path);
void save(const std::filesystem::path& path, std::string_view data);

// Names with their data. The main file comes first: the program, or the object file of a module.
using Files = std::vector<std::pair<std::string, std::string>>;
// Write all files into a folder. If this fails, restore the old files. Replaces only files that an earlier build of the
// same owner listed. Throws Error without a change if another file is in the way, or if the folder has files but no
// list of this owner. The owner is the file name of the program. All modules have the same owner.
void publish(const Files& files, const std::filesystem::path& out, const std::string& owner);

// Start a program, wait for it and return its exit code. On Linux, return the negative number of the signal that ended
// the program.
int64_t start(const std::vector<std::filesystem::path>& command);
// The path at which the system finds a program, or an empty path if there is none.
std::filesystem::path which(const std::string& name);
// The path of the program that is running.
std::filesystem::path executable();
}
