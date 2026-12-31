#pragma once
// Each entry is a separate program. Only owned data can leave its Compilation.
#include <functional>

#include "compile.hpp"
#include "json.hpp"

namespace vg {
struct Check {
  std::filesystem::path source;
  std::vector<std::filesystem::path> files;
  std::optional<Error> error;
  std::vector<Diagnostic> warnings;
  std::string target;
  Json plan, demand, steady;
};

Check check(Options options, bool plan = false, const std::function<void(string_view)>& checkNative = {});
bool isEntry(const std::filesystem::path& source, const Overlay& overlay = {});
bool entryTokens(std::span<const struct Token> tokens);
std::vector<std::filesystem::path> discover(const std::filesystem::path& folder, const Overlay& overlay = {});
Json report(const std::vector<Check>& results, const Options& options);
}
