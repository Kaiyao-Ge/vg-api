// The command line of VG.
#include <pthread.h>

#include <iostream>
#include <random>
#include <set>
#include <sstream>

#include "check.hpp"
#include "files.hpp"
#include "llvm.hpp"
#include "lsp.hpp"
#include "native.hpp"
#include "schedule.hpp"
#include "streams.hpp"
#include "text.hpp"
#include "vg.hpp"
#include "../runtime/platform.hpp"

namespace fs = std::filesystem;
using namespace vg;

// Sets the console to UTF-8 and restores the old code page at the end of its lifetime, because the user's compiler
// needs the code page of the user.
struct Utf8 {
#ifdef _WIN32
  UINT before = GetConsoleOutputCP();
  Utf8() { SetConsoleOutputCP(CP_UTF8); }
  ~Utf8() { SetConsoleOutputCP(before); }
#else
  Utf8() {}
#endif
};

static void say(std::ostream& stream, const std::string& text) {
  const Utf8 page;
  stream << text << std::endl;
}

#ifdef _WIN32
constexpr string_view EXE = ".exe";
#else
constexpr string_view EXE = "";
#endif
constexpr string_view USAGE = R"(Build and run VG programs.

  vg run SOURCE [OPTION]... [-- ARGUMENT...]   Build a program and start it
  vg build SOURCE [OPTION]...                  Build a program
  vg check FILE...|DIR [OPTION]...             Check programs through dispatch planning without building them
  vg lsp                                       Start the language server on standard input and output
  vg module SOURCE --export FUNCTION... --out FOLDER
                                               Make functions that a C++ program can call
  vg emit SOURCE --out FOLDER [OPTION]...      Write what the compiler makes, for VG developers.
                                               Replaces files with the same names.
                                               The source - is the standard input
  vg --version                                 Show the version

  --target vulkan|native   Where gpu functions run. A program without any runs on the CPU
  --out FOLDER             Folder that this application or module owns
  --native FILE            Add C or C++ source (run, build) or check it without linking (check)
  --abi                    Write C declarations and names for all extern cpu functions (emit)
  --export FUNCTION...     Select the functions called from C++ (module, emit, check)
  --json                   Print one JSON report (check)
  --plan                   Include dispatch, scheduling and storage decisions in the JSON report (check)
  --dump-plan              Show dispatches, origins, array access and scheduling decisions (run, build)
  --after PLACE            Stop there and write the program as text (emit)
  --no-fuse                Disable loop inference, fusion and draw grouping (emit)
  --reference              Use sequential VG definitions for integer sums and scans (emit))";

struct Arguments {
  std::string command;
  fs::path source, out;
  Options options;
  std::string after;
  std::vector<fs::path> native, program, inputs;
  bool dumpPlan = false, json = false, plan = false, abi = false;
};

static Arguments parse(const std::vector<std::string>& words) {
  Arguments result;
  auto wrong = [](const std::string& message) { throw Error(message + ". Run vg alone for help"); };
  auto& command = result.command = words[0];
  if (!among(command, "run", "build", "module", "emit", "check", "lsp")) wrong("Unknown command " + command);
  for (size_t i = 1; i < words.size(); ++i) {
    const auto& word = words[i];
    auto option = [&](string_view name, string_view commands) {
      return word == name && commands.find(command) != commands.npos;
    };
    auto value = [&] {
      if (++i == words.size() || words[i].starts_with("--")) wrong(word + " needs a value");
      return words[i];
    };
    if (option("--", "run")) {
      while (++i < words.size()) result.program.push_back(fromUtf8(words[i]));
    } else if (option("--target", "run build module emit check lsp")) {
      result.options.target = value();
      if (!among(result.options.target, "vulkan", "native")) wrong("The target is vulkan or native");
    } else if (option("--out", "run build module emit")) {
      result.out = fs::absolute(fromUtf8(value())).lexically_normal();
    } else if (option("--native", "run build check")) {
      result.native.push_back(fs::absolute(fromUtf8(value())));
    } else if (option("--abi", "emit")) {
      result.abi = true;
    } else if (option("--dump-plan", "run build")) {
      result.dumpPlan = true;
    } else if (option("--json", "check")) {
      result.json = true;
    } else if (option("--plan", "check")) {
      result.plan = result.json = true;
    } else if (option("--export", "module emit check")) {
      result.options.exports.push_back(value());
      while (i + 1 < words.size() && !words[i + 1].starts_with("--")) result.options.exports.push_back(words[++i]);
    } else if (option("--after", "emit")) {
      result.after = value();
      if (!placeNamed(result.after)) wrong("Unknown place " + result.after);
    } else if (option("--no-fuse", "emit")) {
      result.options.fuse = false;
    } else if (option("--reference", "emit")) {
      result.options.reference = true;
    } else if (command == "check" && !word.starts_with("--")) {
      result.inputs.push_back(fromUtf8(word));
    } else if (command != "lsp" && result.source.empty() && !word.starts_with("--")) {
      result.source = word == "-" ? fs::path(word) : resolved(fromUtf8(word));
    } else {
      wrong("Unexpected " + word);
    }
  }
  if (command != "lsp" && result.source.empty() && result.inputs.empty()) wrong("vg " + command + " needs a source file");
  if ((command == "module" || command == "emit") && result.out.empty()) wrong("vg " + command + " needs --out");
  if (command == "module" && result.options.exports.empty()) wrong("vg module needs --export");
  if (result.abi && (!result.options.exports.empty() || !result.after.empty() || !result.options.fuse ||
                     result.options.reference))
    wrong("--abi cannot be combined with --export, --after, --no-fuse or --reference");
  return result;
}

static std::string compileNative(string_view declarations, const std::vector<fs::path>& sources,
                                 const Program* program = nullptr);

static int checkFiles(const Arguments& arguments) {
  std::vector<Check> results;
  std::set<fs::path> seen;
  auto options = arguments.options;
  std::function<void(string_view)> checkNative;
  if (!arguments.native.empty()) checkNative = [&](string_view header) { compileNative(header, arguments.native); };
  for (auto& path : arguments.inputs) {
    auto invalid = [&](const std::string& message) {
      auto& result = results.emplace_back();
      result.source = fs::absolute(path);
      result.error.emplace("E0101", message, nullptr);
      result.error->path = utf8(result.source);
    };
    try {
      auto source = resolved(path);
      std::vector<fs::path> entries{source};
      if (fs::is_directory(source)) {
        if (!options.exports.empty()) {
          invalid("Give the source file of the module with --export");
          continue;
        }
        entries = discover(source);
        if (entries.empty()) invalid("No VG entry in " + utf8(source));
      }
      for (auto& entry : entries)
        if (seen.insert(entry).second) {
          options.source = entry;
          results.push_back(check(options, arguments.plan, checkNative));
        }
    } catch (const fs::filesystem_error& error) {
      invalid("Cannot access " + utf8(error.path1()));
    }
  }
  if (arguments.json) say(std::cout, report(results, options).dump());
  bool failed = false;
  for (auto& result : results) {
    if (result.error) failed = true;
    if (arguments.json) continue;
    if (result.error) say(std::cerr, join(utf8(result.source), "\n", result.error->what()));
    else say(std::cout, join(utf8(result.source), " (", result.target, ") OK"));
  }
  return failed;
}

// The folder with lib/. The launchers, the samples and LLVM lie beside this program.
static const fs::path& home() {
  static const auto found = [] {
    auto folder = executable().parent_path();
    while (!fs::exists(folder / "lib/prelude.vg")) {
      if (folder == folder.parent_path()) throw Error("The folder lib/ of VG is missing");
      folder = folder.parent_path();
    }
    return folder;
  }();
  return found;
}

static fs::path beside(string_view name) { return executable().parent_path() / name; }

// The user's own compiler, for the user's own C and C++ files.
static fs::path compiler(const char* variable, std::initializer_list<const char*> names) {
#ifdef _WIN32
  auto chosen = _wgetenv(fs::path(variable).c_str());
#else
  auto chosen = std::getenv(variable);
#endif
  if (chosen && *chosen) return chosen;
  for (auto name : names)
    if (auto found = which(name); !found.empty()) return found;
  throw Error(join("extern cpu functions need a compiler. Set ", variable, " to one that takes GCC options"));
}

struct Folder : fs::path {
  Folder() : path(fs::temp_directory_path() / join("vg-", std::random_device()())) {
    if (!fs::create_directory(*this)) throw Error("Cannot create temporary folder " + utf8(*this));
  }
  ~Folder() {
    std::error_code ignored;
    fs::remove_all(*this, ignored);
  }
};

// Force the same prototypes in every translation unit, even if the source forgets the include.
// Only a build needs the support code, objects, C++ linker and reachable definitions.
static std::string compileNative(string_view declarations, const std::vector<fs::path>& sources, const Program* program) {
  Folder folder;
  auto check = [](const std::vector<fs::path>& command) {
    if (start(command)) throw Error(utf8(command[0].filename()) + " failed");
  };
  const auto include = folder / "vg_native.h";
  save(include, declarations);
  const auto cxx = [] { return compiler("CXX", {"g++", "c++", "clang++"}); };
  std::vector<fs::path> link;
  auto all = sources;
  if (program) {
    link = {cxx(), "-shared"};
#ifdef _WIN32
    link.insert(link.end(), {"-static", "-Wl,--export-all-symbols,--no-insert-timestamp"});
#elif defined(__APPLE__)
    link.insert(link.end(), {"-mmacosx-version-min=" VG_MACOS_MIN, "-Wl,-install_name,@rpath/native.dylib"});
#endif
    for (auto& [name, f] : program->functions)
      if (f.external && f.provided.empty()) {
#ifdef __APPLE__
        link.push_back(join("-Wl,-u,_", symbol(name, f)));
#else
        link.push_back(join("-Wl,--require-defined=", symbol(name, f)));
#endif
      }
    all.insert(all.begin(), home() / "runtime/extern.c");
  }
  for (auto& source : all) try {
    const bool c = source.extension() == ".c";
    std::vector<fs::path> command{c ? compiler("CC", {"gcc", "cc", "clang"}) : cxx(),
                                  "-x", c ? "c" : "c++", c ? "-std=c11" : "-std=c++20", "-O3", "-fPIC",
                                  "-I", folder, "-I", home() / "runtime", "-include", include};
#ifdef __APPLE__
    command.push_back("-mmacosx-version-min=" VG_MACOS_MIN);
#endif
    if (program) {
      link.push_back(folder / join(link.size(), ".o"));
      command.insert(command.end(), {"-c", source, "-o", link.back()});
    } else {
      command.insert(command.end(), {"-fsyntax-only", source});
    }
    check(command);
  } catch (Error& error) {
    error.path = utf8(source);
    throw;
  }
  if (!program) return {};
  link.insert(link.end(), {"-o", folder / nativeName});
  check(link);
  return contents(folder / nativeName);
}

static void dumpPlan(const Program& program) {
  const Utf8 page;
  Table<Node, Node> sizes;
  for (auto& [name, length] : program.axes) sizes[make(Global, I32, {}, name)] = length;
  for (size_t i = 0; i < program.plan.size(); ++i) {
    auto& batch = program.plan[i];
    const Node op = batch.loops[0];
    const auto site = op->site ? op->site->label() : std::string(batch.function);
    std::cout << "kernel=" << i << " " << name(op->op) << " " << op->name << " " << site;
    if (program.target == "native") std::cout << " extent=" << dump(op->args[1]);
    for (auto& [array, type, mode] : batch.arrays) std::cout << " " << array << ":" << mode;
    std::cout << "\n";
    for (auto& decision : batch.storagePlan()) std::cout << "  " << site << " " << decision << "\n";
    for (auto& [_, reuse] : program.reuse)
      if (reuse.function == batch.function)
        std::cout << "  " << site << " " << reuse.decision(batch, program) << "\n";
    if (auto key = program.results.find(batch.function))
      std::cout << "  " << site << " reuse complete " << listed(key->outputs, ", ")
                << " if input versions, scalars and lengths match\n";
    else if (auto reason = program.reuseRejected.find(batch.function))
      std::cout << "  " << site << " cannot reuse " << batch.function << ": " << *reason << "\n";
    if (auto& s = batch.schedule)
      std::cout << "  " << site << " schedule " << s->strategy() << " candidate, axes "
                << (s->swap ? "swapped" : "in source order") << ", guards=" << s->tests.size() << "\n";
    else if (batch.swapped)
      std::cout << "  " << site << " schedule shader, axes swapped\n";
    else if (!batch.scheduleReason.empty())
      std::cout << "  " << site << " schedule original, " << batch.scheduleReason << "\n";
    if (batch.tests.empty()) continue;
    std::cout << "  " << site << " no bounds checks if ";
    for (auto separator = ""; Node test : batch.tests)
      std::cout << separator << dump(substitute(test, sizes)), separator = " && ";
    std::cout << "\n";
  }
  if (program.plan.empty()) std::cout << "host only\n";
  std::cout.flush();
}

// The compiled program and its other files.
static std::map<std::string, std::string> compiled(Program& program, const Options& options) {
  auto files = products(program, options);
  Folder folder;
  const auto tools = beside("llvm"), object = folder / "app.o", library = folder / programName;
  auto& ir = files.at("app.ll");
#ifdef _WIN32
  // COFF expects this marker when a function uses floating point. There is no CRT startup object in our DLL.
  ir += "\n@_fltused = constant i32 0\n";
#endif
  save(object, objectFile(ir, tools));
#ifdef _WIN32
  std::vector<fs::path> command{tools / "lld-link.exe", "/dll", "/noentry", "/noimplib", "/timestamp:0",
      "/nodefaultlib", "/export:vg_program,data", fs::path(L"/out:" + library.native()), object,
      tools / "ucrtbase.lib", tools / "kernel32.lib"};
#elif defined(__APPLE__)
  std::vector<fs::path> command{"/usr/bin/clang", "-dynamiclib", "-mmacosx-version-min=" VG_MACOS_MIN,
      "-Wl,-exported_symbol,_vg_program,-install_name,@rpath/app.dylib", object, "-o", library};
#else
  std::vector<fs::path> command{tools / "mold", "-shared", "--eh-frame-hdr", "-z", "defs", object,
      "-L/lib/x86_64-linux-gnu", "-L/lib64", "-L/usr/lib64", "-l:libm.so.6", "-l:libc.so.6", "-o", library};
#endif
  if (start(command)) throw Error(utf8(command.front()) + " failed to link " + programName);
  files[programName] = contents(library);
  return files;
}

static fs::path build(const Arguments& arguments) {
  auto options = arguments.options;
  std::string declarations;
  if (!arguments.native.empty()) options.nativeHeader = &declarations;
  auto program = compile(contents(arguments.source), Place::Plan, options);
  if (arguments.dumpPlan) dumpPlan(program);
  for (auto& [name, f] : program.functions)
    if (f.external && f.provided.empty() && arguments.native.empty())
      throw Error(join("extern cpu ", name, " has no definition. Pass its C or C++ file with --native"));
  // A program is a copy of the launcher beside its code, shaders and meshes.
  const auto exe = utf8(arguments.source.stem()) + std::string(EXE);
  const auto launcher = beside("launchers") / join(program.target, EXE);
  if (!fs::exists(launcher)) throw Error(utf8(launcher) + " is missing. docs/install.md says how to build it");
  Files files{{exe, contents(launcher)}};
  for (auto& entry : fs::directory_iterator(launcher.parent_path()))
    if (entry.path().extension() == ".dll" ||
        (program.target == "vulkan" && entry.path().filename() == "libMoltenVK.dylib"))
      files.emplace_back(utf8(entry.path().filename()), contents(entry.path()));
  auto resources = compiled(program, arguments.options);
  if (options.nativeHeader) resources[nativeName] = compileNative(declarations, arguments.native, &program);
  resources.erase("app.ll");
  for (auto& [name, data] : resources) files.emplace_back("resources/" + name, std::move(data));
  auto out = arguments.out;
  if (out.empty()) out = home() / "dist" / arguments.options.target / arguments.source.stem();
  publish(files, out, exe);
  return out / fromUtf8(exe);
}

static void emit(const Arguments& arguments) {
  const auto input = arguments.source == "-" ? std::string{std::istreambuf_iterator<char>(std::cin), {}}
                                             : contents(arguments.source);
  std::map<std::string, std::string> files;
  if (arguments.abi) {
    files = nativeFiles(input, arguments.options);
  } else if (const auto& after = arguments.after; !after.empty()) {
    files[after + ".ir"] = write(compile(input, *placeNamed(after), arguments.options));
  } else {
    auto program = compile(input, Place::Plan, arguments.options);
    files = compiled(program, arguments.options);
    if (program.exports.size()) {
      auto escaped = [](const fs::path& path) {
        std::string result;
        for (char c : utf8(path)) result += c == '$' ? "$$" : c == ' ' ? "\\ " : c == '#' ? "\\#" : std::string(1, c);
        return result;
      };
      auto& list = files["module.d"] = escaped(arguments.out / "vg_module.hpp") + ":";
      for (auto file : std::set<string_view>(program.files.begin(), program.files.end()))
        list += " " + escaped(fromUtf8(file));
      // Only compilation tells us which shaders the module needs. Rebuild if any of them disappears.
      for (auto& [name, data] : files)
        if (name.ends_with(".spv")) list += " " + escaped(arguments.out / name);
      list += "\n";
    }
  }
  if (arguments.command == "module") {
    Files all{{programName, std::move(files.at(programName))}};
    files.erase(programName), files.erase("app.ll");
    std::ranges::move(files, std::back_inserter(all));
    return publish(all, arguments.out, "vg module");  // The same owner for all, so one module can replace another.
  }
  fs::create_directories(arguments.out);
  for (auto& [name, data] : files) save(arguments.out / name, data);
}

#ifdef _WIN32
// Ctrl+C ends the VG program. This process continues, so that it can restore the code page of the console.
static ::BOOL WINAPI survive(DWORD event) { return event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT; }
#endif

static int64_t play(const std::vector<fs::path>& command) {
#ifdef _WIN32
  SetConsoleCtrlHandler(survive, true);
#endif
  const Utf8 page;
  return start(command);
}

static int run(const std::vector<std::string>& words) try {
  if (words.empty()) return say(std::cout, std::string(USAGE)), 0;
  if (words == std::vector<std::string>{"--version"}) return say(std::cout, "VG " VG_VERSION), 0;
  auto arguments = parse(words);
  if (arguments.source != "-") arguments.options.source = arguments.source;
  arguments.options.library = home() / "lib";
  arguments.options.samples = beside("samples");
  if (arguments.command == "lsp") return lsp(arguments.options);
  if (arguments.command == "check") return checkFiles(arguments);
  Compilation compilation;
  if (arguments.command == "module" || arguments.command == "emit") return emit(arguments), 0;
  const auto exe = build(arguments);
  if (arguments.command == "build") return say(std::cout, utf8(exe)), 0;
  auto command = arguments.program;
  command.insert(command.begin(), exe);
  const auto code = play(command);
  // A VG program returns 0, or 1 after an error message. On Windows, 0xC000013A means that the user pressed Ctrl+C.
  // With any other code the program has printed no message, so print one here.
  if (code != 0 && code != 1 && code != 0xC000013A) {
    std::ostringstream text;
    text << "The program ended abnormally with code ";
    if (code > 255) text << "0x" << std::uppercase << std::hex;
    text << code;
    say(std::cerr, text.str());
  }
  return int(code);
} catch (const Error& error) {
  say(std::cerr, error.what());
  return 1;
} catch (const fs::filesystem_error& error) {  // Do not print what(), because it uses the code page of Windows.
  say(std::cerr, "Cannot access " + utf8(error.path2().empty() ? error.path1() : error.path2()));
  return 1;
} catch (const std::exception& error) {
  say(std::cerr, join("VG compiler error: ", error.what()));
  return 3;
}

int vg::command(const std::vector<std::string>& words) {
  struct Work {
    const std::vector<std::string>& words;
    int code = 3;
  } work{words};
  // Run in a thread with a large stack, because the passes recurse over expressions.
  pthread_attr_t deep;
  pthread_attr_init(&deep);
  pthread_attr_setstacksize(&deep, 64 << 20);
  pthread_t thread;
  const bool failed = pthread_create(&thread, &deep, [](void* data) -> void* {
    auto& work = *static_cast<Work*>(data);
    work.code = run(work.words);
    return nullptr;
  }, &work);
  if (failed) say(std::cerr, "VG compiler error: no memory for its stack");
  else pthread_join(thread, nullptr);
  return work.code;
}
