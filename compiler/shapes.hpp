#pragma once
// Axes stay explicit until every check and version is settled, then become one address.
#include "ir.hpp"

namespace vg {
Node lane();  // The index of the launched loop.
std::vector<Node> axes(Node x);
// The loop count that visits every element of this array once.
Node shape(Node array);
// An integer that the host computes before the launch and passes to the kernel.
Node hidden(Program& program, Node value);
// Kernels receive extents as hidden integers and only compute flat addresses. `sources` maps a version or an owner
// array to the original array, which has the same extents.
Node flatten(Program& program, Node node, Nodes params = {}, const Table<Node>& sources = {});
// A loop over the flat index, which starts by computing the axes.
Node unfold(Node loop);
}
