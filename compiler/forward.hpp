#pragma once
// A CPU call may forward a device scalar without observing its contents.
#include "ir.hpp"

namespace vg {
// Follow plain scalar bindings from producers to actual GPU consumers.
void forwardValues(Program& program);
}
