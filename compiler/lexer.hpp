#pragma once
// The tokens of a program and of all files that it imports.
#include <filesystem>

#include "compile.hpp"

namespace vg {
struct SourceFile {
  string_view path, name;  // The second is for messages and programs. It tells nothing about the folders of the user.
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
  std::vector<Token> tokens;  // Those of the library come first. The last one is empty.
  size_t library;             // The number of its tokens.
};

Source sourceTokens(string_view program, const Options& options);
}
