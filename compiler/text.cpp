#include "text.hpp"

#include <unordered_map>

namespace vg {
namespace {
template<class T> concept Record = requires { T::title; };
using Rows = std::vector<std::string>;

struct Lines {
  char mark;
  Rows rows = {};
  std::unordered_map<std::string, std::string> known = {};

  // Adds a line and returns its number. A shared line that already exists is not added again.
  std::string number(const std::string& line, bool shared = true) {
    auto next = mark + std::to_string(rows.size());
    if (shared)
      if (auto [found, fresh] = known.emplace(line, next); !fresh) return found->second;
    rows.push_back(join(next, " ", line));
    return next;
  }
};

struct Writer {
  Lines types{'$'}, sites{'@'}, nodes{'%'};
  std::unordered_map<const Op*, std::string> known;

  static std::string line(const Rows& rows) {
    std::string result;
    for (auto& row : rows) result += (result.empty() ? "" : " ") + row;
    return result;
  }
  Rows fields(const auto& x) {
    Rows result;
    x.fields(x, [&](auto& value) { result.push_back(put(value)); });
    return result;
  }

  Rows rows(const auto& value) { return {put(value)}; }
  template<class T> Rows rows(const std::vector<T>& values) { return rows(std::span(values)); }
  template<class T> Rows rows(std::span<const T> values) {
    Rows result;
    for (auto& value : values) result.push_back(put(value));
    return result;
  }
  template<class K> Rows rows(const Set<K>& values) {
    Rows result;
    for (auto& value : values) result.push_back(put(value));
    std::ranges::sort(result);
    return result;
  }
  template<class V, class K> Rows rows(const Table<V, K>& values) {
    Rows result;
    for (auto& [key, value] : values) result.push_back(line({put(key), put(value)}));
    return result;
  }

  std::string put(bool value) { return value ? "true" : "false"; }
  std::string put(std::integral auto value) { return std::to_string(value); }
  std::string put(string_view value) {
    std::string result = "\"";
    for (char c : value) {
      if (among(c, '"', '\\', '\n', '\r')) result += '\\';
      result += c == '\n' ? 'n' : c == '\r' ? 'r' : c;
    }
    return result + '"';
  }
  std::string put(Nothing) { return "none"; }
  std::string put(Type value) { return value ? types.number(line(fields(*value))) : "none"; }
  std::string put(const Site* value) { return value ? sites.number(line(fields(*value))) : "none"; }
  std::string put(const Size& value) { return value.node ? put(value.node) : put(value.number); }
  std::string put(const Conflict& value) { return put(std::tuple(value.minimum, value.message, value.site)); }
  template<class T> std::string put(const std::optional<T>& value) { return value ? put(*value) : "none"; }
  template<class A, class B> std::string put(const std::pair<A, B>& value) { return put(std::tuple(value)); }
  template<class... T> std::string put(const std::tuple<T...>& value) {
    return "(" + line(std::apply([&](auto&... x) { return Rows{put(x)...}; }, value)) + ")";
  }
  template<class T> std::string put(const std::vector<T>& values) { return "(" + line(rows(values)) + ")"; }
  template<class K> std::string put(const Set<K>& values) { return "{" + line(rows(values)) + "}"; }
  template<class V, class K> std::string put(const Table<V, K>& values) { return "[" + line(rows(values)) + "]"; }
  std::string put(const Record auto& value) {
    Rows result;
    value.fields(value, [&](string_view name, auto& x) { result.push_back(join(name, " ", put(x))); });
    return join(value.title, "(", line(result), ")");
  }
  std::string put(Node root) {
    if (!root) return "none";
    // Use an explicit stack instead of recursion, because expressions can be deep.
    for (std::vector stack{root}; !stack.empty();) {
      Node n = stack.back();
      auto operands = n->args + n->body;
      std::erase_if(operands, [&](Node x) { return known.contains(x.at); });
      stack.insert(stack.end(), operands.rbegin(), operands.rend());
      if (!operands.empty()) continue;
      stack.pop_back();
      if (known.contains(n.at)) continue;
      auto args = line(rows<Node>(n->args)), body = line(rows<Node>(n->body));
      auto shared = args.empty() && body.empty() && !n->site;
      known[n.at] = nodes.number(line({put(name(n->op)), put(n->type), "(" + args + ")", put(n->name),
                                       "(" + body + ")", put(n->site)}), shared);
    }
    return known[root.at];
  }
};
}

std::string write(const Program& program) {
  Writer writer;
  std::string entries;
  program.fields(program, [&](string_view name, auto& value) {
    for (auto& row : writer.rows(value)) entries += join(name, " ", row, "\n");
  });
  std::string result;
  for (auto* table : {&writer.types, &writer.sites, &writer.nodes})
    for (auto& row : table->rows) result += row + "\n";
  return result + entries;
}
}
