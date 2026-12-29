#pragma once
// Loops that read a matrix across its rows, and their variants that read a copy with the axes exchanged.
#include "ir.hpp"

namespace vg {
// Finds the reads a[base + o*step + i] of a loop, where o is the last axis of the launch and i counts from 0 to
// `columns` inside each lane. Neighbouring lanes then read elements that are `step` apart. All of these reads stay in
// one rectangle. Adds the variant of `batch` that reads them from a copy, with the conditions of the host in its tests.
// `from` is the batch without the checks that the host has covered, or `batch` itself.
void turn(Program& program, std::vector<Batch>& batches, size_t batch, size_t from);
}
