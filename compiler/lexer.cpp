#include "lexer.hpp"

#include <cstdio>

#include "files.hpp"
#include "utf8.hpp"

namespace vg {
namespace fs = std::filesystem;
namespace {
constexpr string_view SPACE = " \t\n\r\f\v", DIGITS = "0123456789",
    LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789";

struct Piece {
  size_t size;
  bool gap = false;  // Spaces and comments.
  std::string problem = {};
};

size_t span(string_view text, size_t at, string_view chars) {
  return std::min(text.find_first_not_of(chars, at), text.size());
}
bool digit(string_view text, size_t at) { return at < text.size() && DIGITS.find(text[at]) != DIGITS.npos; }

size_t numberEnd(string_view text) {
  size_t end = span(text, 0, DIGITS);
  if (text.substr(end).starts_with('.')) end = span(text, end + 1, DIGITS);
  if (end < text.size() && among(text[end], 'e', 'E')) {
    size_t power = end + 1;
    if (power < text.size() && among(text[power], '+', '-')) ++power;
    if (digit(text, power)) end = span(text, power, DIGITS);
  }
  return end + (end < text.size() && among(text[end], 'f', 'F'));
}

Piece next(string_view text) {
  const char c = text[0];
  if (c == '"') {
    for (size_t i = 1; i < text.size() && text[i] && text[i] != '\n'; ++i) {
      if (text[i] == '"') return {i + 1};
      if (text[i] == '\\' && text.substr(i + 1, 1) != "\n") ++i;
    }
    return {0, false, "Expected a UTF-8 string without NUL"};
  }
  if (text.starts_with("//")) return {std::min(text.find('\n'), text.size()), true};
  if (text.starts_with("/*")) {
    auto end = text.find("*/", 2);
    if (end == text.npos) return {0, false, "This comment has no end"};
    return {end + 2, true};
  }
  if (!c) return {0, false, "Only comments can contain NUL"};
  if (SPACE.find(c) != SPACE.npos) return {span(text, 0, SPACE), true};
  if (digit(text, 0) || (c == '.' && digit(text, 1))) return {numberEnd(text)};
  if (LETTERS.find(c) != LETTERS.npos) return {span(text, 0, LETTERS)};
  if (static_cast<unsigned char>(c) > '~') {
    size_t size = 1;
    while (size < text.size() && (text[size] & 0xC0) == 0x80) ++size;
    char code[16];
    std::snprintf(code, sizeof code, "%04X", unsigned(decode(text.substr(0, size))[0]));
    return {0, false, join("Only comments and strings can contain ", text.substr(0, size), " (U+", code, ")")};
  }
  const auto two = text.substr(0, 2);
  const bool pair = among(two, "++", "--", "&&", "||", "<<", ">>") ||
                    (two.size() == 2 && two[1] == '=' && string_view("-+*/%<>=!").find(c) != string_view::npos);
  return {pair ? 2u : 1u};
}

struct InvalidEncoding : Error {
  using Error::Error;
};

bool valid(string_view text) {
  for (size_t i = 0; i < text.size();) {
    const auto c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) {
      ++i;
      continue;
    }
    const size_t size = c < 0xC2 ? 0 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : c < 0xF5 ? 4 : 0;
    if (!size || i + size > text.size()) return false;
    for (size_t k = 1; k < size; ++k)
      if ((text[i + k] & 0xC0) != 0x80) return false;
    const char32_t code = decode(text.substr(i, size))[0];
    if ((size == 3 && code < 0x800) || (size == 4 && code < 0x10000) || code > 0x10FFFF ||
        (code >= 0xD800 && code < 0xE000))
      return false;
    i += size;
  }
  return true;
}
}

std::vector<Token> tokenize(string_view source, const SourceFile* file) {
  if (!valid(source)) throw InvalidEncoding("E0101", join(file->name, " is not UTF-8"), nullptr);
  // Some editors start a UTF-8 file with a byte order mark.
  if (source.starts_with("\uFEFF")) source.remove_prefix(3);
  std::string plain;
  for (size_t i = 0; i < source.size(); ++i)
    if (source[i] != '\r') plain += source[i];
    else if (source.substr(i + 1, 1) != "\n") plain += '\n';
  source = keep(plain);
  std::vector<Token> result;
  Token place{{}, file, 1, 1, source.substr(0, source.find('\n'))};
  while (!source.empty()) {
    auto piece = next(source);
    if (!piece.problem.empty()) {
      Site site{file->name, place.line, place.column, place.code, {}, {}, {}, file->path};
      fail("E0101", piece.problem, &site);
    }
    place.text = source.substr(0, piece.size);
    if (!piece.gap) result.push_back(place);
    source.remove_prefix(piece.size);
    for (size_t i = 0; i < piece.size; ++i) {
      if ((place.text[i] & 0xC0) != 0x80) ++place.column;
      if (place.text[i] != '\n') continue;
      auto rest = string_view(place.text.data() + i + 1, piece.size - i - 1 + source.size());
      ++place.line, place.column = 1, place.code = rest.substr(0, rest.find('\n'));
    }
  }
  place.text = {};
  result.push_back(place);
  return result;
}

fs::path importPath(const fs::path& source, string_view name) { return resolved(source.parent_path() / fromUtf8(name)); }

std::string sourceText(const fs::path& path, const Options& options) {
  // Also remember missing imports: a later edit may provide that file.
  if (options.dependencies) options.dependencies->push_back(path);
  if (options.overlay)
    if (auto it = options.overlay->find(path); it != options.overlay->end()) return it->second;
  return contents(path);
}

namespace {
struct Modules {
  fs::path folder, library;
  const Options& options;
  Set<> files = {};
  Token end = {};
  std::vector<Token> tokens[2] = {};  // Of the program, then of the library.
  // When editing a prelude dependency, the implicit import may reach the root first.
  fs::path root = {};
  string_view program = {};

  // The name of a file in messages.
  const SourceFile* file(const fs::path& path) {
    const bool shipped = path.parent_path() == library;
    auto local = path.lexically_relative(folder);
    auto name = join(shipped ? "vg/lib/" : "", utf8(shipped ? path.filename() : local.empty() ? path : local));
    auto memory = std::pmr::polymorphic_allocator<SourceFile>(&now->memory).allocate(1);
    return std::construct_at(memory, keep(utf8(path)), keep(name), shipped);
  }

  // Resolve the leading imports of a module once, relative to the declaring file.
  void add(const fs::path& path, string_view source, std::vector<string_view> active = {}) {
    auto own = file(path);
    files.add(own->path);
    auto words = options.cache ? options.cache->lex(source, own) : tokenize(source, own);
    size_t i = 0;
    for (; words[i].text == "import"; ++i) {
      auto& start = words[i];
      auto fail = [&](string_view message) {
        Site site{own->name, start.line, start.column, start.code, {}, {}, {}, own->path, start.width()};
        vg::fail("E0101", message, &site);
      };
      auto name = words[++i].text;
      if (!name.starts_with('"') || name.size() < 3 || words[++i].text != ";") fail("Expected import \"path.vg\";");
      name = name.substr(1, name.size() - 2);
      fs::path child;
      std::string code;
      try {
        child = importPath(path, name);
        if (!files.has(utf8(child))) code = child == root ? std::string(program) : sourceText(child, options);
      } catch (const std::runtime_error&) {  // Also thrown for cyclic links and invalid paths.
        auto message = join("Cannot read ", name, ". Import paths are relative to the importing file.");
        std::error_code error;
        const auto leaf = fromUtf8(name).filename();
        if (leaf.extension() == ".vg" && fs::is_regular_file(library / leaf, error)) {
          const auto hint = (library / leaf).lexically_proximate(path.parent_path());
          if (utf8(hint) != name) message += join(" Try import \"", utf8(hint), "\";");
        }
        fail(message);
      }
      auto known = keep(utf8(child));
      if (known == own->path || std::ranges::count(active, known)) fail(join("Cyclic import of ", file(child)->name));
      if (files.has(known)) continue;
      active.push_back(own->path);
      try {
        add(child, code, active);
      } catch (const InvalidEncoding&) {
        fail(join(name, " is not UTF-8"));
      }
      active.pop_back();
    }
    auto& to = tokens[own->library];
    to.insert(to.end(), words.begin() + i, words.end() - 1);
    if (active.empty()) end = words.back();
  }
};
}

void traceImports(const fs::path& root, const Options& options) {
  Compilation compilation;
  Modules modules{root.parent_path(), resolved(options.library), options};
  modules.add(root, sourceText(root, options));
}

Source sourceTokens(string_view program, const Options& options) {
  auto root = resolved(options.source.empty() ? "<source>" : options.source);
  Modules modules{root.parent_path(), resolved(options.library), options};
  auto prelude = modules.library / "prelude.vg";
  modules.root = root;
  modules.program = program;
  if (root != prelude) modules.add(prelude, sourceText(prelude, options));
  if (!modules.files.has(utf8(root))) modules.add(root, program);
  auto& [own, tokens] = modules.tokens;
  const auto library = tokens.size();
  tokens.insert(tokens.end(), own.begin(), own.end());
  tokens.push_back(modules.end);
  return {keep(utf8(root)), modules.files, tokens, library};
}
}
