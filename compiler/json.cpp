#include "json.hpp"

#include <algorithm>
#include <charconv>
#include <stdexcept>

#include "utf8.hpp"

namespace vg {
using std::string_view;

int Json::integer(int fallback) const {
  if (auto number = std::get_if<Number>(&data)) {
    const auto& s = number->text;
    int value;
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error == std::errc{} && end == s.data() + s.size()) return value;
  }
  return fallback;
}

const std::string& Json::str() const {
  static const std::string empty;
  auto s = std::get_if<std::string>(&data);
  return s ? *s : empty;
}

const Json::Array& Json::array() const {
  static const Array empty;
  auto a = std::get_if<Array>(&data);
  return a ? *a : empty;
}

const Json& Json::operator[](string_view key) const {
  static const Json none;
  if (auto fields = std::get_if<Object>(&data))
    if (auto i = fields->find(key); i != fields->end()) return i->second;
  return none;
}

static void quote(std::string& out, string_view s) {
  constexpr auto digits = "0123456789abcdef";
  out += '"';
  for (unsigned char c : s) {
    if (c < ' ') out += "\\u00", out += digits[c >> 4], out += digits[c & 15];
    else {
      if (c == '"' || c == '\\') out += '\\';
      out += char(c);
    }
  }
  out += '"';
}

void Json::write(std::string& out) const {
  if (null()) out += "null";
  else if (auto s = std::get_if<std::string>(&data)) quote(out, *s);
  else if (auto n = std::get_if<Number>(&data)) out += n->text;
  else if (auto b = std::get_if<bool>(&data)) out += *b ? "true" : "false";
  else if (auto fields = std::get_if<Object>(&data)) {
    out += '{';
    for (auto& [key, value] : *fields) {
      if (out.back() != '{') out += ',';
      quote(out, key);
      out += ':';
      value.write(out);
    }
    out += '}';
  } else {
    out += '[';
    for (auto& value : array()) {
      if (out.back() != '[') out += ',';
      value.write(out);
    }
    out += ']';
  }
}

std::string Json::dump() const {
  std::string out;
  write(out);
  return out;
}

Json Json::parse(string_view text) {
  auto require = [](bool ok) {
    if (!ok) throw std::invalid_argument("Invalid JSON");
  };
  auto space = [&] { text.remove_prefix(std::min(text.size(), text.find_first_not_of(" \t\r\n"))); };
  auto take = [&](string_view token) {
    if (!text.starts_with(token)) return false;
    text.remove_prefix(token.size());
    return true;
  };
  auto unit = [&] {
    require(text.size() >= 4);
    unsigned code;
    auto [end, error] = std::from_chars(text.data(), text.data() + 4, code, 16);
    require(error == std::errc{} && end == text.data() + 4);
    text.remove_prefix(4);
    return code;
  };
  auto string = [&] {
    require(take("\""));
    std::string s;
    while (!take("\"")) {
      require(!text.empty() && static_cast<unsigned char>(text.front()) >= ' ');
      if (!take("\\")) s += text.front(), text.remove_prefix(1);
      else if (take("u")) {
        unsigned c = unit();
        if (c >= 0xD800 && c <= 0xDBFF) {
          require(take("\\u"));
          unsigned low = unit();
          require(low >= 0xDC00 && low <= 0xDFFF);
          c = 0x10000 + ((c - 0xD800) << 10) + low - 0xDC00;
        }
        require(c < 0xD800 || c > 0xDFFF);
        append(s, c);
      } else {
        require(!text.empty());
        auto i = string_view("\"\\/bfnrt").find(text.front());
        require(i != text.npos);
        s += "\"\\/\b\f\n\r\t"[i];
        text.remove_prefix(1);
      }
    }
    return s;
  };
  auto digits = [&] {
    auto n = std::min(text.size(), text.find_first_not_of("0123456789"));
    require(n != 0);
    text.remove_prefix(n);
  };
  auto value = [&](auto& self, int depth) -> Json {
    space();
    require(depth < 128 && !text.empty());
    if (take("null")) return {};
    if (take("true")) return true;
    if (take("false")) return false;
    if (text.front() == '"') return string();
    if (take("{")) {
      Object fields;
      space();
      if (!take("}")) {
        do {
          space();
          auto key = string();
          space();
          require(take(":"));
          fields.emplace(std::move(key), self(self, depth + 1));
          space();
        } while (take(","));
        require(take("}"));
      }
      return fields;
    }
    if (take("[")) {
      Array items;
      space();
      if (!take("]")) {
        do {
          items.push_back(self(self, depth + 1));
          space();
        } while (take(","));
        require(take("]"));
      }
      return items;
    }
    auto number = text;
    take("-");
    if (!take("0")) digits();
    if (take(".")) digits();
    if (take("e") || take("E")) {
      if (!take("+")) take("-");
      digits();
    }
    Json n;
    n.data = Number{std::string(number.substr(0, number.size() - text.size()))};
    return n;
  };
  auto result = value(value, 0);
  space();
  require(text.empty());
  return result;
}
}
