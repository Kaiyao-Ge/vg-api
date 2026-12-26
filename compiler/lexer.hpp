#pragma once
// The tokens of a program and of all files that it imports.
#include <filesystem>

#include "compile.hpp"

namespace vg {
struct SourceFile {
  string_view path, name;  // `name` is for messages and programs, relative to the main file if possible.
  bool library;
};

struct Token {
  string_view text;
  const SourceFile* file;
  int line, column;
  string_view code;  // The whole line.
};

struct Source {
  string_view root;
  Set<> files;
  std::vector<Token> tokens;  // The tokens of the library come first. The last token is empty.
  size_t library;             // The number of tokens of the library.
};

Source sourceTokens(string_view program, const Options& options);
}
