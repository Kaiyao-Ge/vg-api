#include "compile.hpp"

#include "access.hpp"
#include "aot.hpp"
#include "codegen.hpp"
#include "logical.hpp"
#include "native.hpp"
#include "parser.hpp"
#include "plan.hpp"
#include "streams.hpp"
#include "targets.hpp"
#include "text.hpp"

namespace vg {
std::optional<Place> placeNamed(string_view name) {
  auto found = std::ranges::find(PLACES, name);
  if (found == std::end(PLACES)) return {};
  return Place(found - PLACES);
}

Program compile(string_view input, Place start, Place end, const Options& options) {
  Program program;
  if (start == Place::Source) {
    auto source = sourceTokens(input, options);
    Parser parser(source);
    parser.parse(options.exports);
    program = parser.bind(options.fuse);
  } else {
    program = read(input);
  }
  auto pass = [&](Place place, auto step) {
    if (start < place && place <= end) step();
  };
  pass(Place::Access, [&] { checkProgram(program, options.reference); });
  pass(Place::Streams, [&] { lowerStreams(program); });
  pass(Place::Logical, [&] { share(program); });
  pass(Place::Target, [&] { program = adapt(std::move(program), options.target, options.reference); });
  pass(Place::Plan, [&] { finalize(program, options.reference && program.target == "vulkan"); });
  return program;
}

std::string emit(string_view input, Place start, Place end, const Options& options) {
  if (end < Place::Typed) {
    auto source = sourceTokens(input, options);
    Parser parser(source);
    if (end == Place::Parse) {
      parser.parse(options.exports);
      return write(parser.program(true, {}));
    }
    std::string result;
    for (auto& token : source.tokens)
      result += join(quoted(token.text), " ", quoted(token.file->name), " ", token.line, " ", token.column, "\n");
    return result;
  }
  return write(compile(input, start, end, options));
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
