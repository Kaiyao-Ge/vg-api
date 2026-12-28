#pragma once
// JSON values used by the command line and the language server.
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vg {
struct Json {
  using Object = std::map<std::string, Json, std::less<>>;
  using Array = std::vector<Json>;
  Json() = default;
  Json(bool x) : data(x) {}
  Json(int x) : data(Number{std::to_string(x)}) {}
  Json(size_t x) : data(Number{std::to_string(x)}) {}
  Json(std::string x) : data(std::move(x)) {}
  Json(std::string_view x) : data(std::string(x)) {}
  Json(const char* x) : data(std::string(x)) {}
  Json(Array x) : data(std::move(x)) {}
  Json(Object x) : data(std::move(x)) {}
  Json(std::initializer_list<Object::value_type> fields) : data(Object(fields)) {}

  bool null() const { return std::holds_alternative<std::monostate>(data); }
  bool object() const { return std::holds_alternative<Object>(data); }
  bool flag() const { return std::get_if<bool>(&data) && std::get<bool>(data); }
  int integer(int fallback = 0) const;
  const std::string& str() const;
  const Array& array() const;
  const Json& operator[](std::string_view key) const;
  std::string dump() const;
  static Json parse(std::string_view text);

private:
  // Preserve the spelling of numbers, including request IDs.
  struct Number { std::string text; };
  std::variant<std::monostate, bool, Number, std::string, Array, Object> data;
  void write(std::string& result) const;
};
}
