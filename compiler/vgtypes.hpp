#pragma once
// Type rules shared by CPU expressions, vertex functions and fragment bodies.
#include <functional>

#include "layout.hpp"

namespace vg {
using Fail = std::function<void(string_view)>;  // Reports an error by throwing. It must not return.

// What replaces a GLSL name such as texture in VG, for error messages. Empty for other names.
string_view replaced(string_view name);
// The name of an image format in runtime/frames.hpp.
string_view surface(Type kind, string_view form);
// The result type of a function of the runtime, or nullptr for other names.
Type runtimeFunction(string_view name);
Node member(Node base, string_view field, const Records& records, const Fail& fail);
Node storeTarget(Node store, const Records& records);
// A value as literals, with Construct for vectors, matrices and records. Without `value`, every part is zero.
Node filled(Type kind, const Records& records);
Node filled(Type kind, const Records& records, const Value& value);
// Returns true for an integer literal, with or without a minus sign.
bool whole(Node node);
Node constructor(Type kind, Nodes args, const Fail& fail);
}
