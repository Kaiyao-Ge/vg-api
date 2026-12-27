#pragma once
// The command line of a launcher and of every finished program.
#include <string>
#include <vector>
#include "backend.hpp"

using Execute = std::function<decltype(vg::execute)>;
// Runs the program beside this executable.
void launch(const std::vector<std::string>& arguments, const Execute& execute = vg::execute);
