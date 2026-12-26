#include "layout.hpp"

#include <charconv>
#include <cmath>
#include <cstring>

#include "instructions.hpp"

namespace vg {
Layouts layouts(const Records& records) {
  Layouts result;
  for (auto& [kind, size, alignment] : {std::tuple{I32, 4, 4}, {F32, 4, 4}, {VEC2, 8, 8}, {VEC3, 12, 16},
                                        {VEC4, 16, 16}, {MAT4, 64, 16}})
    result[kind] = {size, alignment};
  for (auto& [name, fields] : records) {
    Layout record{0, 1};
    for (auto& [_, kind] : fields) {
      auto& part = result.at(kind);
      record.alignment = std::max(record.alignment, part.alignment);
      record.offsets.push_back(part.align(record.size));
      record.size = record.offsets.back() + part.size;
    }
    record.size = record.align(record.size);
    result[type(name)] = record;
  }
  return result;
}

// As Python writes a float: the shortest digits, with an exponent for very large and very small numbers.
static std::string decimal(double number) {
  char data[32];
  auto end = std::to_chars(data, data + sizeof data, number, std::chars_format::scientific).ptr;
  std::string digits(data, end), sign;
  if (digits[0] == '-') sign = "-", digits.erase(0, 1);
  auto e = digits.find('e');
  int exponent = std::stoi(digits.substr(e + 1)), size;
  digits.erase(e);
  if (digits.size() > 1) digits.erase(1, 1);
  size = int(digits.size());
  if (exponent < -4 || exponent >= 16)
    return join(sign, digits.substr(0, 1), size > 1 ? "." : "", digits.substr(1), "e", exponent < 0 ? "-" : "+",
                std::abs(exponent) < 10 ? "0" : "", std::abs(exponent));
  if (exponent < 0) return join(sign, "0.", std::string(-exponent - 1, '0'), digits);
  if (size <= exponent + 1) return join(sign, digits, std::string(exponent + 1 - size, '0'), ".0");
  return join(sign, digits.substr(0, exponent + 1), ".", digits.substr(exponent + 1));
}

std::string show(Type kind, double number) {
  return kind == BOOL ? number ? "true" : "false" : kind == I32 ? show(int64_t(number)) : decimal(number);
}

double parsed(string_view literal) {
  double number = 0;
  auto [_, error] = std::from_chars(literal.data(), literal.data() + literal.size(), number);
  return error == std::errc::result_out_of_range ? std::strtod(std::string(literal).c_str(), nullptr) : number;
}

static double truncated(double x) {
  x = std::trunc(x);
  if (!(x >= -0x1p31 && x < 0x1p31)) throw NoValue{"outside the range of int"};
  return x + 0.0;  // An integer has no negative zero.
}

double step(Type kind, double value) {
  if (kind == I32) return truncated(value);
  if (kind == F32 && !std::isfinite(value = float(value))) throw NoValue{"outside the range of float"};
  return value;
}

static double shift(double count) {
  if (!(count >= 0 && count < 32)) throw NoValue{"shift count outside 0 to 31"};
  return std::exp2(count);
}

static double divided(Type kind, double x, double y) {
  if (!y) throw NoValue{kind == I32 ? "division by zero" : "float division by zero"};
  return x / y;
}

// Operations with a value for each component.
bool computes(Code op) {
  return op == Cast || op == Construct || op == Neg || op == Not || op == BitNot ||
         among(op, Add, Sub, Mul, Div, Mod, Equal, NotEqual, Less, LessEqual, Greater, GreaterEqual, BitAnd, BitOr,
               BitXor, ShiftLeft, ShiftRight);
}

static double compute(Node node, std::span<const double> x) {
  const Type kind = node->args[0]->type;
  auto whole = [&](int i) { return int64_t(x[i]); };
  switch (node->op) {
    case Add: return x[0] + x[1];
    case Sub: return x[0] - x[1];
    case Mul: return x[0] * x[1];
    case Div: return divided(kind, x[0], x[1]);
    case Mod: return x[0] - x[1] * truncated(divided(kind, x[0], x[1]));
    case Neg: return -x[0];
    case Equal: return x[0] == x[1];
    case NotEqual: return x[0] != x[1];
    case Less: return x[0] < x[1];
    case LessEqual: return x[0] <= x[1];
    case Greater: return x[0] > x[1];
    case GreaterEqual: return x[0] >= x[1];
    case Not: return !x[0];
    case BitAnd: return double(whole(0) & whole(1));
    case BitOr: return double(whole(0) | whole(1));
    case BitXor: return double(whole(0) ^ whole(1));
    case BitNot: return double(~whole(0));
    case ShiftLeft: return int32_t(uint32_t(whole(0) * int64_t(shift(x[1]))));
    case ShiftRight: return std::floor(x[0] / shift(x[1]));
    default: return x[0];
  }
}

Node varying(Node node, const Records&) {
  for (Node n : walk(node)) {
    auto entry = n->op == Builtin ? instruction(n) : nullptr;
    if ((!is(n, Literal, Select, Member) && !computes(n->op) && !(entry && entry->value)) ||
        among(n->type, IVEC2, STRING))
      return n;
  }
  return {};
}

static Value evaluate(Node node, const Records& records) {
  const Type kind = node->type;
  if (node->op == Literal) {
    if (kind == BOOL) return {double(node->name == "true")};
    return {step(kind, parsed(node->name))};
  }
  if (node->op == Select) return evaluate(node->args[evaluate(node->args[0], records).number ? 1 : 2], records);
  std::vector<Value> values;
  for (Node a : node->args) values.push_back(evaluate(a, records));
  if (node->op == Member) {
    auto& parts = values[0].parts;
    auto from = node->args[0]->type;
    if (from == MAT4) return parts.at(node->name[0] - '0');
    if (!width(from)) return parts.at(records.at(from->name).index(node->name));
    Value result;
    for (int i : components(node->name)) result.parts.push_back(parts.at(i));
    return result.parts.size() > 1 ? result : result.parts[0];
  }
  auto entry = node->op == Builtin ? instruction(node) : nullptr;
  if (entry && entry->whole) {
    auto result = entry->value(values);
    for (auto& part : result.parts) part.number = step(F32, part.number);
    return result.parts.empty() ? Value{step(kind, result.number)} : result;
  }
  auto one = [&](std::vector<Value> x) {
    if (entry) return Value{step(kind == BOOL || kind == I32 ? kind : F32, entry->value(x).number)};
    std::vector<double> numbers;
    for (auto& v : x) numbers.push_back(v.number);
    return Value{step(width(kind) ? F32 : kind, compute(node, numbers))};
  };
  if (int size = width(kind)) {
    if (node->op == Construct) {
      Value all;
      for (auto& v : values)
        if (v.parts.empty()) all.parts.push_back(v);
        else all.parts.insert(all.parts.end(), v.parts.begin(), v.parts.end());
      values = {all.parts.size() > 1 ? all : all.parts[0]};
    }
    Value result;
    for (int i = 0; i < size; ++i) {
      std::vector<Value> row;
      for (auto& v : values) row.push_back(v.parts.empty() ? v : v.parts.at(i));
      result.parts.push_back(one(row));
    }
    return result;
  }
  return among(kind, BOOL, I32, F32) ? one(values) : Value{0, values};
}

Value constant(Node node, const Records& records) {
  // An arm that is not chosen may have no value, but it is a constant expression as well.
  if (Node n = varying(node, records)) throw NoValue{"expected a constant expression", n->site};
  return evaluate(node, records);
}

static void put(std::string& data, size_t at, const auto& value) {
  std::memcpy(data.data() + at, &value, sizeof value);
}

std::string pack(Node node, const Layouts& abi) {
  const Type kind = node->type;
  if (node->op == Select) return pack(node->args[constant(node->args[0]).number ? 1 : 2], abi);
  auto& layout = abi.at(kind);
  std::string data(layout.size, '\0');
  if (among(kind, I32, F32)) {
    auto number = constant(node).number;
    kind == I32 ? put(data, 0, int32_t(number)) : put(data, 0, float(number));
  } else if (width(kind)) {
    auto value = constant(node);
    for (size_t i = 0; i < value.parts.size(); ++i) put(data, 4 * i, float(value.parts[i].number));
  } else {
    for (size_t i = 0; i < node->args.size(); ++i) {
      auto part = pack(node->args[i], abi);
      data.replace(kind == MAT4 ? 16 * i : layout.offsets.at(i), part.size(), part);
    }
  }
  return data;
}

std::pair<std::string, Table<std::pair<int, int>>> globalsData(const Program& program, const Layouts& abi) {
  std::pair<std::string, Table<std::pair<int, int>>> result;
  auto& [data, places] = result;
  for (auto& [name, init] : program.values) {
    auto& layout = abi.at(init->type);
    data.resize(layout.align(int(data.size())));
    places[name] = {int(data.size()), layout.size};
    data += pack(init, abi);
  }
  return result;
}
}
