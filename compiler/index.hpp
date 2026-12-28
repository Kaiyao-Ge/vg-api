#pragma once
// One view of the program per entry. Positions follow Location, including in unsaved files.
#include <memory>

#include "compile.hpp"
#include "native.hpp"

namespace vg {
struct Symbol {
  std::string name, detail, kind;  // function, struct, field, constant, variable or parameter
  Location definition, occurrence;
  std::optional<NativeDeclaration> native = {};
  bool library = false, exported = false;
};

struct IndexStats {
  size_t files = 0, declarations = 0, functions = 0;  // Recomputed by the last update.
};

class SemanticIndex {
  struct State;
  std::unique_ptr<State> state;

 public:
  SemanticIndex();
  ~SemanticIndex();
  SemanticIndex(SemanticIndex&&) noexcept;
  SemanticIndex& operator=(SemanticIndex&&) noexcept;
  IndexStats stats;
  std::optional<bool> program;  // Unknown if the source could not be tokenized.
  std::vector<Error> diagnostics;

  // editsOnly means only the contents of open buffers can have changed.
  void update(string_view program, Options options, bool editsOnly = false);
  std::optional<Symbol> lookup(string_view path, int line, int column) const;
  // Source declarations available to native code, valid until the next update.
  std::span<const Symbol> interfaces() const;
  std::vector<Location> references(string_view path, int line, int column, bool declaration) const;
  std::vector<Symbol> completion(string_view path, int line, int column) const;
};
}
