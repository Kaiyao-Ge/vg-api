#include "text.hpp"

#include <charconv>
#include <unordered_map>

namespace vg {
namespace {
template<class T> concept Record = requires { T::title; };
using Rows = std::vector<std::string>;

struct Lines {
  char mark;
  Rows rows = {};
  std::unordered_map<std::string, std::string> known = {};

  // The number of this line. Lines that stand for a value are shared.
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
  Rows rows(const Names& values) { return rows(Set<>{{values.begin(), values.end()}}); }
  template<class V, class K> Rows rows(const Table<V, K>& values) {
    Rows result;
    for (auto& [key, value] : values) result.push_back(line({put(key), put(value)}));
    return result;
  }

  std::string put(bool value) { return value ? "true" : "false"; }
  std::string put(std::integral auto value) { return std::to_string(value); }
  std::string put(string_view value) { return quoted(value); }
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
    // A long expression must not need a deep stack.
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

struct Reader {
  string_view text;
  std::vector<Type> types;
  std::vector<const Site*> sites;
  std::vector<Node> nodes;

  bool next(string_view word) {
    if (!text.starts_with(word)) return false;
    text.remove_prefix(word.size());
    return true;
  }
  void take(string_view word) {
    if (!next(word)) throw std::runtime_error(join("Expected ", word, " before ", text.substr(0, 60)));
  }
  // A value and the space behind it.
  void get(auto& value) {
    pick(value);
    next(" ");
  }
  template<class T> T get() {
    T value{};
    get(value);
    return value;
  }
  void fields(auto& x) {
    x.fields(x, [&](auto& value) { get(value); });
  }

  void pick(bool& value) {
    value = next("true");
    if (!value) take("false");
  }
  void pick(std::integral auto& value) {
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc()) throw std::runtime_error(join("Expected a number before ", text.substr(0, 60)));
    text.remove_prefix(end - text.data());
  }
  void pick(string_view& value) {
    std::string result;
    size_t i = 1;
    for (; text[i] != '"'; ++i) {
      const bool escaped = text[i] == '\\';
      char c = text[i += escaped];
      result += escaped && c == 'n' ? '\n' : escaped && c == 'r' ? '\r' : c;
    }
    text.remove_prefix(i + 1);
    value = keep(result);
  }
  void pick(Nothing&) { take("none"); }
  void entry(char mark, auto& table, auto& value) {
    if (next("none")) return;
    take({&mark, 1});
    size_t i;
    pick(i);
    value = table.at(i);
  }
  void pick(Type& value) { entry('$', types, value); }
  void pick(const Site*& value) { entry('@', sites, value); }
  void pick(Node& value) { entry('%', nodes, value); }
  void pick(Size& value) {
    if (text.starts_with('%')) pick(value.node);
    else pick(value.number);
  }
  void pick(Conflict& value) {
    auto parts = std::tie(value.minimum, value.message, value.site);
    pick(parts);
  }
  template<class T> void pick(std::optional<T>& value) {
    if (!next("none")) pick(value.emplace());
  }
  template<class A, class B> void pick(std::pair<A, B>& value) {
    auto parts = std::tie(value.first, value.second);
    pick(parts);
  }
  template<class... T> void pick(std::tuple<T...>& value) {
    take("(");
    std::apply([&](auto&... x) { (get(x), ...); }, value);
    take(")");
  }
  template<class T> void pick(std::vector<T>& values) {
    take("(");
    while (!next(")")) add(values);
  }
  template<class K> void pick(Set<K>& values) {
    take("{");
    while (!next("}")) add(values);
  }
  template<class V, class K> void pick(Table<V, K>& values) {
    take("[");
    while (!next("]")) add(values);
  }
  void pick(Record auto& value) {
    take(value.title), take("(");
    value.fields(value, [&](string_view name, auto& x) { take(name), take(" "), get(x); });
    take(")");
  }

  void add(auto& value) { get(value); }
  template<class T> void add(std::vector<T>& values) { get(values.emplace_back()); }
  template<class K> void add(Set<K>& values) { values.rows.push_back(get<K>()); }
  void add(Names& values) { values.insert(get<string_view>()); }
  template<class V, class K> void add(Table<V, K>& values) {
    auto key = get<K>();
    get(values.rows.emplace_back(key, V{}).second);
  }

  void row(char mark) {
    size_t number;
    get(number);
    if (mark == '$') {
      TypeData x;
      fields(x);
      types.push_back(type(x.name, x.element, x.rank));
    } else if (mark == '@') {
      Site x;
      fields(x);
      sites.push_back(place(x));
    } else {
      auto op = *code(get<string_view>());
      auto kind = get<Type>();
      auto args = get<std::vector<Node>>();
      auto name = get<string_view>();
      auto body = get<std::vector<Node>>();
      nodes.push_back(make(op, kind, args, name, body, get<const Site*>()));
    }
    take("\n");
  }
};
}

std::string quoted(string_view text) {
  std::string result = "\"";
  for (char c : text) {
    if (among(c, '"', '\\', '\n', '\r')) result += '\\';
    result += c == '\n' ? 'n' : c == '\r' ? 'r' : c;
  }
  return result + '"';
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

Program read(string_view text) {
  Reader reader{text, {}, {}, {}};
  Program program;
  for (char mark : {'$', '@', '%'})
    while (reader.next({&mark, 1})) reader.row(mark);
  program.fields(program, [&](string_view name, auto& value) {
    while (reader.next(join(name, " "))) {
      reader.add(value);
      reader.take("\n");
    }
  });
  if (!reader.text.empty()) throw std::runtime_error(join("Unexpected ", reader.text.substr(0, 60)));
  return program;
}
}
