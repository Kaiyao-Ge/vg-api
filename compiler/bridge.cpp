#include "bridge.hpp"

#include <cctype>

namespace vg {
namespace {
struct Word {
  string_view text;
  int line, column;
  size_t parent, close = 0;
};

bool identifier(char c) { return c == '_' || std::isalnum((unsigned char)c) || (unsigned char)c >= 128; }

// Skip preprocessor lines and // comments, including escaped newlines.
size_t lineEnd(string_view s) {
  size_t i = 0;
  while ((i = s.find('\n', i)) != s.npos) {
    size_t end = i && s[i-1] == '\r' ? i-1 : i;
    if (!end || s[end-1] != '\\') return i;
    ++i;
  }
  return s.size();
}

size_t literalEnd(string_view s, size_t quote) {
  if (quote) {  // Raw string. The closing delimiter repeats up to 16 characters.
    size_t open = s.find('(', quote+1);
    if (open == s.npos || open-quote > 17) return s.size();
    auto delimiter = s.substr(quote+1, open-quote-1);
    for (size_t i = open; (i = s.find(')', i+1)) != s.npos;)
      if (s.substr(i+1).starts_with(delimiter) && s.substr(i+1+delimiter.size()).starts_with('"'))
        return i+2+delimiter.size();
  } else {
    for (size_t i = 1; i < s.size(); ++i) {
      if (s[i] == s[0]) return i+1;
      if (s[i] == '\\') ++i;
    }
  }
  return s.size();
}

// Keep tokens and balanced delimiters only for unconditional source. Never expand includes or macros.
std::vector<Word> words(string_view s) {
  if (s.starts_with("\xef\xbb\xbf")) s.remove_prefix(3);
  std::vector<Word> out{{{}, 0, 0, 0}};
  int line = 1, column = 1, conditional = 0;
  size_t parent = 0;
  while (!s.empty()) {
    size_t n = 1;
    bool skip = false;
    if (s.starts_with('#')) {
      n = lineEnd(s);
      auto directive = s.substr(0, n);
      directive.remove_prefix(std::min(directive.find_first_not_of(" \t", 1), n));
      if (directive.starts_with("if")) ++conditional;
      if (directive.starts_with("endif") && conditional) --conditional;
      auto file = directive.substr(std::min(directive.find_first_not_of(" \t", 7), directive.size()));
      skip = !directive.starts_with("include") ||
             (!file.starts_with("\"vg_native.h\"") && !file.starts_with("<vg_native.h>"));
    } else if (s.starts_with("//")) {
      n = lineEnd(s);
      skip = true;
    } else if (s.starts_with("/*")) {
      auto end = s.find("*/", 2);
      n = end == s.npos ? s.size() : end+2;
      skip = true;
    } else if (s[0] == '"' || s[0] == '\'') {
      n = literalEnd(s, 0);
    } else if (identifier(s[0])) {
      bool number = std::isdigit((unsigned char)s[0]);
      while (n < s.size() && (identifier(s[n]) || (number && s[n] == '\''))) ++n;
      auto prefix = s.substr(0, n);
      if (s.substr(n).starts_with('"') &&
          (prefix == "R" || prefix == "uR" || prefix == "u8R" || prefix == "UR" || prefix == "LR"))
        n = literalEnd(s, n);
    } else if (s.starts_with("::") || s.starts_with("->")) n = 2;
    else skip = std::isspace((unsigned char)s[0]);

    auto token = s.substr(0, n);
    if (!skip && !conditional) {
      size_t i = out.size();
      out.push_back({token, line, column, parent});
      if (token == "(" || token == "[" || token == "{") parent = i;
      auto open = out[parent].text;
      if ((token == ")" && open == "(") || (token == "]" && open == "[") || (token == "}" && open == "{")) {
        out[parent].close = i;
        parent = out[parent].parent;
      }
    }
    for (unsigned char c : token)
      if (c == '\n') ++line, column = 1;
      else if ((c & 0xc0) != 0x80) ++column;
    s.remove_prefix(n);
  }
  return out;
}
}

Bridge bridge(string_view path, string_view source) {
  Bridge result;
  auto tokens = words(source);
  auto at = [&](size_t i) { return i < tokens.size() ? tokens[i].text : string_view{}; };
  auto add = [&](auto& list, size_t i) {
    auto& w = tokens[i];
    list.emplace_back(w.text, Location{std::string(path), w.line, w.column, w.column + int(w.text.size())});
  };
  auto vgName = [&](size_t i, string_view name) {
    return at(i) == "vg" && at(i+1) == "::" && at(i+2) == name && at(i-1) != "::";
  };
  auto module = [&](size_t i) { return vgName(i-4, "Module") && at(i-1) == "&"; };
  auto linkage = [&](size_t i) { return at(i-2) == "extern" && at(i-1) == "\"C\""; };

  // Follow a parameter list or lambda capture to its body. Skip complete groups
  // inside exception specifications and trailing return types.
  auto bodyEnd = [&](size_t close) -> size_t {
    if (!close) return 0;
    size_t i = close+1;
    while (among(at(i), "mutable", "const", "noexcept", "override", "final")) {
      ++i;
      if (at(i-1) == "noexcept" && at(i) == "(" && tokens[i].close) i = tokens[i].close+1;
    }
    if (at(i) == "->") {
      size_t parent = tokens[i].parent;
      for (++i; i < tokens.size() && tokens[i].parent == parent && !among(at(i), "{", ";"); ++i)
        if (tokens[i].close) i = tokens[i].close;
    }
    return at(i) == "{" ? tokens[i].close : 0;
  };
  // A control statement may own a single unbraced statement, including calls
  // whose arguments contain their own blocks and semicolons.
  auto statementEnd = [&](size_t i) -> size_t {
    if (at(i) == "{") return tokens[i].close;
    for (size_t p = i; p < tokens.size() && tokens[p].parent == tokens[i].parent; ++p) {
      if (at(p) == ";") return p;
      if (tokens[p].close) p = tokens[p].close;
    }
    return 0;
  };

  bool c = path.ends_with(".c");
  // Keep only receivers and declarations hiding them, each until its own scope ends.
  struct Binding { string_view name; size_t end; bool receiver; };
  std::vector<Binding> bindings;
  for (size_t i = 1; i < tokens.size(); ++i) {
    size_t parent = tokens[i].parent;
    if (at(i).starts_with('#') && !parent) c = true;  // Explicit inclusion of vg_native.h.
    if (at(i) == "int32_t" && (at(i+1).starts_with("vg_ext_") || at(i+1).starts_with("vg_lib_")) &&
        at(i+2) == "(") {
      bool block = at(parent) == "{" && !tokens[parent].parent && linkage(parent);
      auto prev = at(i-1);
      bool start = prev.empty() || prev.starts_with('#') || prev == ";" || prev == "}" || prev == "{";
      size_t end = tokens[i+2].close;
      if (end && at(end+1) == "noexcept") ++end;
      bool external = parent ? block && start : linkage(i) || (c && start);
      size_t arg = at(i+3) == "struct" ? i+4 : i+3;
      if (at(arg++) != "vg_context" || at(arg++) != "*") continue;
      if (!at(arg).empty() && identifier(at(arg).front())) ++arg;
      if (external && (at(arg) == "," || at(arg) == ")") && end && at(end+1) == "{" && tokens[end+1].close)
        add(result.definitions, i+1);
    }

    while (!bindings.empty() && bindings.back().end <= i) bindings.pop_back();
    if (!identifier(at(i).front())) continue;
    auto prev = at(i-1), next = at(i+1);
    if (among(prev, ".", "->", "::")) continue;
    if (next == "." && at(i+3) == "(") {
      for (auto b = bindings.rbegin(); b != bindings.rend(); ++b)
        if (b->name == at(i)) {
          if (b->receiver) add(result.calls, i+2);
          break;
        }
      continue;
    }

    bool receiver = module(i);
    size_t end = tokens[parent].close;
    if (at(parent) == "[") {
      // A simple capture keeps its binding. An init-capture introduces a new one.
      if (!among(next, "=", "{") || !end) continue;
      if (at(end+1) == "(") end = tokens[end+1].close;
      end = bodyEnd(end);
    } else {
      if (prev.empty() || (!identifier(prev.front()) && !among(prev, "&", "*", ">"))) continue;
      if (!among(next, "=", "{", "(", ";", ")", ",", ":")) continue;
      if (at(parent) == "(" && end) {
        auto head = at(parent-1);
        if (among(head, "for", "if", "while", "switch")) {
          end = statementEnd(end+1);
          if (head == "if" && end && at(end+1) == "else") end = statementEnd(end+2);
        } else {
          // Only a direct vg::run callback gives an auto parameter a known type.
          if (head == "]" && i == parent+3 && at(i-2) == "auto" && prev == "&" && next == ")") {
            size_t capture = tokens[parent-1].parent, run = tokens[capture].parent;
            receiver = at(capture-1) == "," && at(run) == "(" && vgName(run-3, "run");
          }
          end = bodyEnd(end);
        }
      } else if (at(parent) != "{") continue;
    }
    if (end && (receiver || std::ranges::any_of(bindings, [&](auto b) { return b.name == at(i); })))
      bindings.push_back({at(i), end, receiver});
  }
  return result;
}
}
