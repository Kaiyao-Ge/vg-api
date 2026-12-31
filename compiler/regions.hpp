#pragma once
#include "ir.hpp"

namespace vg {
// After lowering collectives, each fixed launch has its own dispatch size.
enum class RegionMode { Automatic, Whole, Local };
string_view reuseSetting();
void regions(Program& program, RegionMode mode);
// Left/right expansion of an input edit in a dynamically bound direct launch.
Table<std::pair<int, int>> changeWindows(const Program&);
}
