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

  int width() const { return int(std::ranges::count_if(text, [](char c) { return (c & 0xC0) != 0x80; })); }
};

std::vector<Token> tokenize(string_view source, const SourceFile* file);
struct TokenCache {
  virtual std::vector<Token> lex(string_view source, const SourceFile* file) = 0;
  virtual ~TokenCache() = default;
};
// source and path are resolved file names. name is the import without quotes.
std::filesystem::path importPath(const std::filesystem::path& source, string_view name);
std::string sourceText(const std::filesystem::path& path, const Options& options);
// Record the explicit imports of a resolved file. All entries share the implicit prelude.
void traceImports(const std::filesystem::path& root, const Options& options);

struct Source {
  string_view root;
  Set<> files;
  std::vector<Token> tokens;  // The tokens of the library come first. The last token is empty.
  size_t library;             // The number of tokens of the library.
};

Source sourceTokens(string_view program, const Options& options);
}
