#pragma once
// From the typed program to the logical one, which every target starts from.
#include "ir.hpp"

namespace vg {
// Check whole-call reuse before any transformation can remove an input.
void checkSteady(Program& program);
// Removes the functions and temporary arrays that the program does not reach, infers array lengths and determines
// which access checks are needed.
void checkProgram(Program& program, bool reference);
// Runs after stream fusion. Adds the sequential sums and scans, preserves array values that get a second name, and
// checks draws and derivatives.
void share(Program& program);
}
