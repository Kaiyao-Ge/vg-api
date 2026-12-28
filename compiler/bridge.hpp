#pragma once
// Source positions only. Resolve these names against the entry's ABI and exports.
#include "ir.hpp"

namespace vg {
struct Bridge {
  std::vector<std::pair<std::string, Location>> definitions, calls;
};
Bridge bridge(string_view path, string_view source);
}
