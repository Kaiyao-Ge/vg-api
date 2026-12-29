#pragma once
#include "ir.hpp"

namespace vg {
struct ScheduledAccess {
  Node array, index;  // After version selection, before flattening.
  bool write;
  // Change in physical address for a step on each launch axis. Empty means unknown.
  Node stride[2];
};

struct Schedule {
  Node loop, interior, reduction;
  std::vector<Node> tests;
  bool swap = false;
  std::vector<ScheduledAccess> accesses;

  string_view strategy() const { return reduction ? "reduction4" : interior ? "interior" : "pointwise"; }
};

void schedule(Batch& batch, Node coordinates, Node flat, Nodes params);
// Consider only the Vulkan variant already selected by the existing launch tests.
void orderShader(Batch& batch, Node coordinates, Nodes params);
}
