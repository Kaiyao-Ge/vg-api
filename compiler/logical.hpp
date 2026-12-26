#pragma once
// From the typed program to the logical one, which every target starts from.
#include "ir.hpp"

namespace vg {
// Keep what the program reaches, infer its lengths and find the checks that it needs.
void checkProgram(Program& program, bool reference);
// Give the values that several launches use one version, after the last change of the loops.
void share(Program& program);
}
