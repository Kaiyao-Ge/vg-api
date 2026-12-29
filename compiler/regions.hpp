#pragma once
#include "ir.hpp"

namespace vg {
// After lowering collectives, each fixed launch has its own dispatch size.
enum class RegionMode { Automatic, Whole, Local };
void regions(Program& program, RegionMode mode);
}
