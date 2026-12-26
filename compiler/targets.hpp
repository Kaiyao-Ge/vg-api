#pragma once
// Turn one analyzed VG program into a plan for the selected execution target.
#include "ir.hpp"

namespace vg {
Program adapt(Program program, string_view target, bool reference);
}
