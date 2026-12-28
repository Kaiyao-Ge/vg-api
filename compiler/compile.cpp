#include "compile.hpp"

#include "access.hpp"
#include "aot.hpp"
#include "codegen.hpp"
#include "elements.hpp"
#include "join.hpp"
#include "logical.hpp"
#include "native.hpp"
#include "parser.hpp"
#include "plan.hpp"
#include "streams.hpp"
#include "targets.hpp"

namespace vg {
std::optional<Place> placeNamed(string_view name) {
  auto found = std::ranges::find(PLACES, name);
  if (found == std::end(PLACES)) return {};
  return Place(found - PLACES);
}

std::map<std::string, std::string> nativeFiles(string_view input, const Options& options) {
  auto source = sourceTokens(input, options);
  Parser parser(source);
  parser.parseDeclarations();
  std::map<std::string, std::string> files;
  files["vg_native.h"] = header(parser, &files["vg_native.def"]);
  return files;
}

Program compile(string_view input, Place end, const Options& options) {
  auto source = sourceTokens(input, options);
  Parser parser(source);
  parser.parse(options.exports);
  if (options.nativeHeader) *options.nativeHeader = header(parser);
  auto program = parser.bind(options.fuse);
  if (end >= Place::Access) checkProgram(program, options.reference);
  if (end >= Place::Streams) lowerStreams(program), keepElements(program, joinLoops(program));
  if (end >= Place::Logical) share(program);
  if (end >= Place::Target) program = adapt(std::move(program), options.target, options.reference);
  if (end >= Place::Plan) finalize(program, options.reference && program.target == "vulkan");
  return program;
}

std::map<std::string, std::string> products(Program& program, const Options& options) {
  std::map<std::string, std::string> files;
  const Launches layout(program);
  if (program.target == "vulkan") assets(program, layout, options, files);
  if (!program.exports.empty()) files["vg_native.h"] = header(program), files["vg_module.hpp"] = moduleHeader(program);
  files["app.ll"] = listing(program, layout);
  return files;
}
}
