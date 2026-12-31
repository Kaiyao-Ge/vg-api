#include "logical.hpp"

#include "borrows.hpp"
#include "instructions.hpp"

namespace vg {
namespace {
// Check the bound program before lowering. Every operand counts, including
// a handle used only for its shape or returned without loading an element.
string_view effect(Node n) {
  switch (n->op) {
    case Call: return n->name == "print" ? "print" : "";
    case Present: return "present";
    case Builtin:
      if (instruction(n) || among(n->name, "textLength", "textAt")) return {};
      return n->name;
    case Global: case MeshRef: case Var: case Literal: case BuiltinVar:
    case Not: case NotEqual: case Mod: case BitAnd: case Mul: case Add: case Sub: case Div:
    case Less: case ShiftLeft: case LessEqual: case Equal: case Greater: case GreaterEqual:
    case ShiftRight: case BitXor: case BitOr: case BitNot: case Neg: case Cast: case Construct:
    case Member: case Select: case Let: case Assign: case Block: case Sequence: case Return:
    case If: case Else: case For: case While: case Break: case Continue:
    case Allocate: case Declared: case Load: case Store: case Merge: case Length: case Axis:
    case Capacity: case Reshape: case Slice: case Slot: case Share: case Distinct: case Index:
    case Parallel: case Range: case Map: case Scan: case Filter: case Reduce: case Stream:
    case Aggregate: case Input: case Build: case Clear: case Sample: case Layer: case Level:
    case Levels: case Mipmaps: case Vertices: case Coverage: case Emit: case Discard:
    case Back: case Front: case Instance: case Target: case Smooth: case In: case Export:
      return {};
    // Device bookkeeping belongs to later passes. Object tables need a key of their own.
    case Unknown: case ObjectItem: case Objects: case ObjectField: case FunctionRef:
    case Apart: case Barrier: case CheckedCount: case Claim: case Counted: case DeviceLength:
    case Fits: case Grow: case Indirect: case Intact: case Owned: case Pack: case Packet:
    case Partials: case Publish: case Reserve: case Snapshot: case Unshare: case Valid: case Word:
      break;
  }
  return "unknown operation";
}

bool global(const Program& p, Node n) {
  return n->op == Global || (n->op == MeshRef && p.meshes.has(n->name)) ||
         (n->op == Var && p.arrays.has(n->name) && !p.names.has(n->name));
}

struct Rejection {
  string_view reason;  // Stable category for the plan and runtime statistics.
  string_view explanation;
};

Rejection dependencies(const Program& p, SteadyCall& c) {
  auto unsupported = [](Node n) { return n->type == STRING || n->type->objects(); };
  constexpr Rejection unknown{"unknown operation", "contains an operation with unknown effects"};
  const auto* producer = p.functions.find(c.producer);
  if (!producer) return unknown;
  if (producer->external) return {"external call", "is an external function"};
  for (Node arg : Nodes(producer->params).drop(c.outputs)) {
    auto param = p.names.get(arg->name, arg->name);
    if (producer->writable.has(arg->name)) return {"writable parameter", text("has a writable parameter ", param)};
    if (unsupported(arg)) return {"unsupported value", text("has an unsupported parameter ", param)};
  }
  if (std::ranges::any_of(p.steady.at(c.id).targets, unsupported))
    return {"unsupported value", "returns an unsupported value"};
  Set<> reached, captured;
  std::vector<string_view> work{c.producer};
  while (!work.empty()) {
    auto name = work.back();
    work.pop_back();
    if (!reached.add(name)) continue;
    auto fn = p.functions.find(name);
    if (!fn) return unknown;
    if (fn->external) return {"external call", text("calls external function ", p.names.get(name, name))};
    auto explain = [&](string_view why) {
      return name == c.producer ? why : text("calls ", p.names.get(name, name), " which ", why);
    };
    for (Node n : walk(fn->body)) {
      if (auto reason = effect(n); !reason.empty())
        return {reason, explain(reason == unknown.reason ? unknown.explanation : text("calls ", reason))};
      if (n->op == Call) work.push_back(n->name);
      if (global(p, n) && captured.add(n->name)) {
        if (unsupported(n)) return {"unsupported value", explain(text("reads unsupported global ", n->name))};
        c.globals.push_back(n);
      }
      for (Node a : writtenBy(n, p.functions)) {
        while (is(a, Member, Load) || isPart(a)) a = a->args[0];
        if (global(p, a)) return {"global write", explain(text("writes a global variable ", a->name))};
      }
    }
  }
  return {};
}
}

void checkSteady(Program& p) {
  struct Uses {
    bool reusable = false;
    string_view initializer, rejection;
  };
  Table<Uses> uses;
  for (auto& [at, c] : p.steadyCalls) {
    auto& use = uses[c.id];
    auto [reason, explanation] = dependencies(p, c);
    c.reason = reason;
    auto call = [&] {
      auto file = at->path == p.steady.at(c.id).site->path ? string_view{} : text(at->file, ", ");
      return text(p.names.get(c.producer, c.producer), " (", file, "line ", at->line, ")");
    };
    if (reason.empty()) {
      if (c.initializer && !p.steady.at(c.id).global) use.initializer = call();
      else use.reusable = true;
    } else if (use.rejection.empty()) use.rejection = text(call(), " ", explanation);
  }
  for (auto& [id, result] : p.steady) {
    const auto& use = uses[id];
    if (use.reusable) continue;
    auto why = use.rejection;
    if (!use.initializer.empty())
      why = text("only the initializer ", use.initializer, " is eligible, and each declaration starts a new history");
    else if (why.empty()) {
      why = text("no direct assignment to ", result.name, " from a reusable function call");
      if (result.assignment) why = text(why, " (see ", result.assignment->label(), ")");
      else if (!result.site->function.empty()) why = text(why, " in ", result.site->function, "()");
    }
    p.warnings[id] = {"W0101", join("steady ", result.name, " never takes effect: ", why), result.site};
  }
}
}
