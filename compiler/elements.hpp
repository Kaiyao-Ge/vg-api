#pragma once
// Keep the array elements that an iteration computes in local variables, and store only those that somebody reads.
#include "ir.hpp"

namespace vg {
// If an iteration stores its own element of an array and then reads this element, the value stays in a local variable,
// and the array gets it once at the end. If nothing reads the contents of the array before they are replaced, the loop
// does not store them at all. The array keeps its length, and the runtime gives it no memory until something uses it.
//
// A launch of a `joined` function certainly stays within the arrays that it accesses with the index of the loop.
void keepElements(Program& program, const Set<>& joined);

// Writable parameters whose contents may be read after this call and after any call to the same function.
struct CallDemand {
  Set<> here, combined;
};
using Demands = Table<CallDemand, const Op*>;
void resultDemand(Program& program, Demands& calls);
}
