#pragma once
// Type rules shared by CPU expressions, vertex functions and fragment bodies.
#include <functional>

#include "layout.hpp"

namespace vg {
using Fail = std::function<void(string_view)>;  // It throws.

// What sampling functions of other languages are called here.
string_view replaced(string_view name);
// The name of an image format in runtime/frames.hpp.
string_view surface(Type kind, string_view form);
// Functions of the runtime.
Type runtimeFunction(string_view name);
Node member(Node base, string_view field, const Records& records, const Fail& fail);
// A value written with literals. The first kind is a zero in every part.
Node filled(Type kind, const Records& records);
Node filled(Type kind, const Records& records, const Value& value);
// An integer literal, with or without a sign.
bool whole(Node node);
Node constructor(Type kind, Nodes args, const Fail& fail);
}
