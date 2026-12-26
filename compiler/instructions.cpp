#include "instructions.hpp"

#include <cmath>

#ifdef _WIN32
// The versions that MinGW adds itself are wrong for large numbers. These are the ones of Windows.
extern "C" double (*__imp_sin)(double), (*__imp_cos)(double);
static double sine(double x) { return __imp_sin(x); }
static double cosine(double x) { return __imp_cos(x); }
#else
static double sine(double x) { return std::sin(x); }
static double cosine(double x) { return std::cos(x); }
#endif

namespace vg {
namespace {
using Values = std::span<const Value>;

Value checked(double value) {
  if (std::isinf(value)) throw NoValue{"math range error"};
  if (std::isnan(value)) throw NoValue{"math domain error"};
  return {value};
}
template<double (*f)(double)> Value unary(Values x) { return checked(f(x[0].number)); }
template<double (*f)(double)> Value logarithm(Values x) {
  if (x[0].number <= 0) throw NoValue{"math domain error"};
  return {f(x[0].number)};
}

Value angle(Values x) {
  if (x[0].number == 0 && x[1].number == 0) throw NoValue{"outside the domain of atan"};
  return {std::atan2(x[0].number, x[1].number)};
}
Value power(Values x) {
  if (x[0].number < 0 || (x[0].number == 0 && x[1].number <= 0)) throw NoValue{"outside the domain of pow"};
  return checked(std::pow(x[0].number, x[1].number));
}
// The first of two equal numbers, as in the other languages.
Value smaller(Values x) { return x[1].number < x[0].number ? x[1] : x[0]; }
Value greater(Values x) { return x[1].number > x[0].number ? x[1] : x[0]; }

double dot(const std::vector<Value>& a, const std::vector<Value>& b) {
  double total = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    double product = float(a[i].number * b[i].number);
    total = i ? float(total + product) : product;
  }
  return total;
}
Value turn(Values x) {
  Value result;
  for (size_t row = 0; row < 4; ++row) {
    std::vector<Value> values;
    for (auto& column : x[0].parts) values.push_back(column.parts[row]);
    result.parts.push_back({dot(values, x[1].parts)});
  }
  return result;
}

const Instruction INSTRUCTIONS[] = {
    {"sin", {F32}, 13, {}, "llvm.sin.f32", unary<sine>},
    {"cos", {F32}, 14, {}, "llvm.cos.f32", unary<cosine>},
    {"tan", {F32}, 15, {}, "tanf", unary<std::tan>},
    {"atan", {F32}, 18, {}, "atanf", unary<std::atan>},
    {"atan", {F32, F32}, 25, {}, "atan2f", angle},
    {"exp", {F32}, 27, {}, "llvm.exp.f32", unary<std::exp>},
    {"log", {F32}, 28, {}, "llvm.log.f32", logarithm<std::log>},
    {"log2", {F32}, 30, {}, "llvm.log2.f32", logarithm<std::log2>},
    {"pow", {F32, F32}, 26, {}, "llvm.pow.f32", power},
    {"sqrt", {F32}, 31, {}, "llvm.sqrt.f32", unary<std::sqrt>},
    {"floor", {F32}, 8, {}, "llvm.floor.f32", [](Values x) { return Value{std::floor(x[0].number) + 0.0}; }},
    {"abs", {F32}, 4, {}, "llvm.fabs.f32", unary<std::fabs>},
    {"min", {F32, F32}, 37, {}, {}, smaller},
    {"max", {F32, F32}, 40, {}, {}, greater},
    {"smoothstep", {F32, F32, F32}, 49},
    {"dot", {F32, F32}, 0, "Dot", {}, [](Values x) { return Value{dot(x[0].parts, x[1].parts)}; }, true},
    {"reflect", {F32, F32}, 71, {}, {}, nullptr, true},  // About 8 % faster than the formula on Radeon.
    {"operator*", {MAT4, F32}, 0, "MatrixTimesVector", {}, turn, true},
    {"dFdx", {F32}, 0, "DPdx"},
    {"dFdy", {F32}, 0, "DPdy"},
    {"abs", {I32}, 5, {}, {},
     [](Values x) { return Value{double(int32_t(uint32_t(int64_t(std::fabs(x[0].number)))))}; }},
    {"min", {I32, I32}, 39, {}, "llvm.smin.i32", smaller},
    {"max", {I32, I32}, 42, {}, "llvm.smax.i32", greater},
    {"transpose", {MAT4}, 0, "Transpose", {}, nullptr, true},
    {"inverse", {MAT4}, 34, {}, {}, nullptr, true},
};
}

const Instruction* instruction(string_view name, Nodes args) {
  for (auto& entry : INSTRUCTIONS)
    if (entry.name == name && std::ranges::equal(entry.params, args, [](Type t, Node a) {
          return t == (width(a->type) ? F32 : a->type);
        }))
      return &entry;
  return nullptr;
}
}
