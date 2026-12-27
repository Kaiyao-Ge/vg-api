#pragma once
// The command line of VG.
#include <string>
#include <vector>

namespace vg {
// Runs one command, prints its messages and returns the exit code.
int command(const std::vector<std::string>& words);
}  // namespace vg
