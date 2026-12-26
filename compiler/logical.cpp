#include "logical.hpp"

#include "access.hpp"
#include "collectives.hpp"
#include "domains.hpp"
#include "streams.hpp"
#include "versions.hpp"

namespace vg {
void checkProgram(Program& program, bool reference) {
  auto& functions = program.functions;
  // Keep main and self-contained kernels (their assignments can size
  // global arrays). Expanded regions need only the caller's scratch.
  Set<> reached, used;
  for (auto& [name, _] : program.arrays)
    if (!program.names.has(name)) used.add(name);
  std::vector<string_view> stack;
  for (auto name : program.exports) stack.push_back(name);
  if (stack.empty())
    for (auto& [name, fn] : functions)
      if (name == "main" || (fn.entry() && fn.params.empty())) stack.push_back(name);
  while (!stack.empty()) {
    auto name = stack.back();
    stack.pop_back();
    if (!reached.add(name)) continue;
    for (Node n : walk(functions.at(name).body)) {
      if (n->op == Call && functions.has(n->name)) stack.push_back(n->name);
      if (n->op == Var && n->type->array()) used.add(n->name);
    }
  }
  program.source = functions;
  std::erase_if(program.startup, [&](Node s) { return !used.has(s->args[0]->name); });
  inferLengths(program, reached, used);
  for (auto* table : {&program.functions, &program.source})
    std::erase_if(table->rows, [&](auto& row) { return !reached.has(row.first); });
  std::erase_if(program.arrays.rows, [&](auto& row) { return !used.has(row.first); });
  inlineScalars(program);
  checkAccess(program, reference);
}

void share(Program& program) {
  // The sequential sum and scan get the source location of the first loop that can use them.
  Table<const Site*> first;
  for (auto& [_, fn] : program.functions)
    for (Node s : fn.body)
      if (integerSum(s)) first.add(definition(s), s->site);
  for (auto& [name, site] : first) program.library[name] = expanded(program, name, site);
  shareValues(program);
  checkDraws(program);
  checkDerivatives(program);
}
}
