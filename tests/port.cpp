// Compares this compiler with the files that `python -m tests.corpus cases` wrote.
//   port CASES START END [NAME...]
// Every program with a text at START goes on to END, where its text or its error must be the same. The last END is
// "products": the shaders, the plan and all other files.
#include <pthread.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <sstream>

#include "../compiler/compile.hpp"
#include "../compiler/files.hpp"

using namespace vg;
namespace fs = std::filesystem;
using Parts = std::map<std::string, std::string>;

static Parts parts(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  Parts result;
  std::string name;
  for (size_t size; file >> name >> size;) {
    file.get();
    file.read(result[name].assign(size, '\0').data(), size);
  }
  return result;
}

static std::string difference(string_view got, string_view expected) {
  for (int line = 1;; ++line) {
    auto a = got.substr(0, got.find('\n')), b = expected.substr(0, expected.find('\n'));
    if (a != b || got.empty() || expected.empty())
      return join("line ", line, "\n  got      ", a.substr(0, 300), "\n  expected ", b.substr(0, 300), "\n");
    got.remove_prefix(std::min(a.size() + 1, got.size())), expected.remove_prefix(std::min(b.size() + 1, expected.size()));
  }
}

struct Run {
  fs::path folder;
  string_view start, end;
  std::vector<fs::path> cases = {};
  std::atomic<size_t> next = 0;
  std::atomic<int> same = 0, wrong = 0;
  std::mutex output = {};

  // The files that differ, with the first difference. No answer if the program does not come from START to END.
  std::optional<std::string> check(const Parts& all) {
    const auto from = start == "source" ? "source" : join(start, ".ir"), to = join(end, ".ir");
    const bool files = end == "products";
    if (!all.contains(from) || !(files ? all.contains("app.ll") : all.contains(to) || all.contains("error"))) return {};
    auto part = [&](const std::string& name) { return all.contains(name) ? all.at(name) : ""; };
    Options options{.source = fromUtf8(part("source_path")), .fuse = part("fuse") != "False",
                    .reference = part("reference") == "True", .library = fs::current_path() / "lib",
                    .samples = fs::current_path() / "build/launchers"};
    if (all.contains("target")) options.target = part("target");
    std::istringstream names(part("exports"));
    for (std::string name; names >> name;) options.exports.push_back(name);

    Compilation compilation;
    std::string failure;
    try {
      const Place first = *placeNamed(start);
      if (!files) {
        auto got = emit(all.at(from), first, *placeNamed(end), options);
        return got == part(to) ? "" : difference(got, all.contains(to) ? part(to) : part("error"));
      }
      std::string result;
      auto program = compile(all.at(from), first, Place::Plan, options);
      auto got = products(program, options);
      for (auto& [name, data] : all)
        if (name.find('.') != name.npos && !name.ends_with(".ir") && !got.contains(name))
          result += name + " is missing\n";
      for (auto& [name, data] : got)
        if (part(name) != data) result += name + " " + difference(data, part(name));
      return result;
    } catch (const Error& error) {
      failure = join("ValueError: ", error.what());
    } catch (const std::exception& error) {
      failure = join("CRASH ", error.what());
    }
    return !all.contains(to) && failure == part("error") ? "" : difference(failure, all.contains(to) ? "" : part("error"));
  }

  void work() {
    for (size_t i; (i = next++) < cases.size();) {
      auto result = check(parts(cases[i]));
      if (!result) continue;
      if (result->empty()) {
        ++same;
        continue;
      }
      std::lock_guard lock(output);
      if (++wrong <= 10) std::printf("%s %s", cases[i].filename().string().c_str(), result->c_str());
    }
  }
};

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  Run run{fs::canonical(argv[1]), argv[2], argv[3]};
  for (int i = 4; i < argc; ++i) run.cases.push_back(run.folder / argv[i]);
  if (argc == 4)
    for (auto& entry : fs::directory_iterator(run.folder)) run.cases.push_back(entry.path());
  std::ranges::sort(run.cases);
  fs::current_path(run.folder / "../../..");  // Names without a folder belong to the tree that wrote the cases.
  pthread_attr_t deep;
  pthread_attr_init(&deep);
  pthread_attr_setstacksize(&deep, 64 << 20);
  std::vector<pthread_t> threads(3);
  for (auto& thread : threads)
    pthread_create(&thread, &deep, [](void* run) -> void* { return static_cast<Run*>(run)->work(), nullptr; }, &run);
  for (auto thread : threads) pthread_join(thread, nullptr);
  std::printf("%d same, %d different\n", run.same.load(), run.wrong.load());
  return run.wrong > 0;
}
