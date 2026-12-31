#include "lsp.hpp"

#include <pthread.h>

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>

#include "bridge.hpp"
#include "check.hpp"
#include "files.hpp"
#include "index.hpp"
#include "json.hpp"
#include "lexer.hpp"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace vg {
namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Array = Json::Array;
using Paths = std::set<fs::path>;

std::optional<Json> readMessage() {
  size_t length = 0;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line == "\r") break;
    auto colon = line.find(':');
    if (colon == line.npos) continue;
    auto name = line.substr(0, colon);
    for (char& c : name)
      if ('A' <= c && c <= 'Z') c += 'a' - 'A';
    if (name != "content-length") continue;
    auto first = line.find_first_not_of(" \t", colon + 1);
    if (first == line.npos) return {};
    auto [end, error] = std::from_chars(line.data() + first, line.data() + line.size(), length);
    if (error != std::errc{} || line.find_first_not_of(" \t\r", end - line.data()) != line.npos) return {};
  }
  if (!std::cin || !length || length > (64 << 20)) return {};
  std::string body(length, '\0');
  if (!std::cin.read(body.data(), body.size())) return {};
  return Json::parse(body);
}

void send(const Json& message) {
  auto body = message.dump();
  std::cout << "Content-Length: " << body.size() << "\r\n\r\n" << body << std::flush;
}

void error(const Json& id, int code, string_view message) {
  send({{"jsonrpc", "2.0"}, {"id", id}, {"error", Json{{"code", code}, {"message", message}}}});
}

fs::path file(string_view uri) {
  if (!uri.starts_with("file://")) return {};
  uri.remove_prefix(7);
  if (uri.starts_with("localhost/")) uri.remove_prefix(9);
  std::string path;
  for (size_t i = 0; i < uri.size(); ++i) {
    if (uri[i] != '%') path += uri[i];
    else {
      if (uri.size() - i < 3) return {};
      unsigned code;
      auto stop = uri.data() + i + 3;
      auto [end, err] = std::from_chars(stop - 2, stop, code, 16);
      if (err != std::errc{} || end != stop || !code) return {};
      path += char(code);
      i += 2;
    }
  }
#ifdef _WIN32
  if (!path.starts_with('/')) path.insert(0, "//");
  else if (path.size() >= 3 && path[2] == ':') path.erase(0, 1);
#endif
  if (path.empty() || path.find('\0') != path.npos || !fromUtf8(path).is_absolute()) return {};
  return resolved(fromUtf8(path));
}

std::string fileUri(const fs::path& path) {
  auto text = utf8(path);
  std::string uri = text.starts_with("//") ? "file:" : text.starts_with('/') ? "file://" : "file:///";
  constexpr auto hex = "0123456789ABCDEF";
  for (unsigned char c : text)
    if (('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z') || ('0' <= c && c <= '9') ||
        string_view("-._~/:").find(c) != string_view::npos) uri += char(c);
    else uri += '%', uri += hex[c >> 4], uri += hex[c & 15];
  return uri;
}

// Convert a line prefix measured by either peer to all three units. An edit needs the byte offset,
// queries need code points, and the client wants UTF-16. CRLF is a single line break.
struct Position {
  size_t byte = 0;
  int points = 0, units = 0;
};

Position position(string_view text, int line, int limit, bool utf16) {
  Position p;
  if (text.starts_with("\uFEFF")) p.byte = 3;
  while (line-- > 0) {
    auto end = text.find_first_of("\r\n", p.byte);
    if (end == text.npos) return {text.size()};
    p.byte = end + 1 + (text.substr(end, 2) == "\r\n");
  }
  while (p.byte < text.size() && (utf16 ? p.units : p.points) < limit) {
    unsigned char c = text[p.byte];
    if (c == '\r' || c == '\n') break;
    ++p.byte;
    while (p.byte < text.size() && (text[p.byte] & 0xC0) == 0x80) ++p.byte;
    p.units += 1 + (c >= 0xF0);
    ++p.points;
  }
  return p;
}

Position position(string_view text, const Json& at) {
  return position(text, at["line"].integer(), at["character"].integer(), true);
}

struct Document {
  std::string uri;
  int version;
};

struct Entry {
  Options options;
  SemanticIndex index;
  std::vector<fs::path> files;
  Paths native, hosts;
  size_t updates = 0, checks = 0;
  bool dirty = true, checked = false, active = false, standalone = false, indexed = false;
  std::optional<Error> problem;
  std::vector<Diagnostic> warnings;

  bool uses(const fs::path& path) const {
    return path == options.source || std::ranges::find(files, path) != files.end();
  }
  Json::Object settings() const {
    const auto& names = options.exports;
    return {{"entry", utf8(options.source)}, {"target", options.target}, {"exports", Array(names.begin(), names.end())}};
  }
  std::string label(const fs::path& root) const {
    auto name = options.source.lexically_relative(root);
    std::string result = utf8(name.empty() ? options.source : name) + " · " + options.target;
    for (auto& symbol : options.exports) result += " " + symbol;
    return result;
  }
};

// A check receives owned snapshots. The editor thread alone owns the indexes and publishes diagnostics.
struct Batch {
  size_t revision;
  Overlay overlay;
  std::vector<std::pair<size_t, Options>> work;
  std::vector<std::pair<size_t, Check>> results;
};

struct Server {
  Options defaults;
  fs::path root;
  Json settings;
  std::vector<Entry> entries;
  Overlay overlay, disk;
  std::map<fs::path, Document> open;
  // Native buffers never participate in VG discovery, diagnostics or background snapshots.
  Overlay nativeOverlay;
  std::map<fs::path, Document> nativeOpen;
  std::map<fs::path, Bridge> bridges;
  std::map<fs::path, Entry> libraryIndexes;
  Paths librarySources, sources;
  std::map<fs::path, std::string> published;
  std::vector<fs::path> prelude;
  bool automatic = true, discovered = false, changed = false, saved = false, editsOnly = false;
  bool initialized = false, shutdown = false, deferred = false;
  std::set<fs::path> candidates;
  Clock::time_point refreshAt = Clock::time_point::max();

  // The reader can receive a cancellation even while a query is running. A superseded check can
  // finish its current program, but never installs that answer or starts another old program.
  std::mutex mutex;
  std::condition_variable ready;
  std::deque<Json> incoming;
  std::map<std::string, bool> requests;
  std::optional<Batch> job, done;
  Clock::time_point checkAt;
  bool stopping = false;
  size_t revision = 0;

  bool pendingEdit() {
    std::lock_guard lock(mutex);
    return std::ranges::any_of(incoming, [](auto& m) {
      auto& method = m["method"].str();
      return method.starts_with("textDocument/did") || method.starts_with("workspace/did");
    });
  }

  void read() {
    for (;;) {
      std::optional<Json> message;
      try {
        message = readMessage();
      } catch (const std::invalid_argument&) {
        message = Json();
      }
      std::lock_guard lock(mutex);
      if (!message) message = Json{{"method", "exit"}};
      auto& method = (*message)["method"].str();
      if (method == "$/cancelRequest") {
        auto it = requests.find((*message)["params"]["id"].dump());
        if (it != requests.end()) it->second = true;
        continue;
      }
      if (!(*message)["id"].null()) requests.emplace((*message)["id"].dump(), false);
      bool exit = method == "exit";
      incoming.push_back(std::move(*message));
      ready.notify_all();
      if (exit) break;
    }
  }

  void checkPrograms() {
    std::unique_lock lock(mutex);
    while (!stopping) {
      if (!job) ready.wait(lock);
      else if (auto due = checkAt; Clock::now() < due) ready.wait_until(lock, due);
      else {
        Batch batch = std::move(*job);
        job.reset();
        for (auto& [i, options] : batch.work) {
          if (stopping || revision != batch.revision) break;
          lock.unlock();
          options.overlay = &batch.overlay;
          try {
            batch.results.emplace_back(i, check(options));
          } catch (const std::exception& e) {
            Check failed;
            failed.error = Error(e.what());
            batch.results.emplace_back(i, std::move(failed));
          }
          lock.lock();
        }
        if (revision == batch.revision) done = std::move(batch);
        ready.notify_all();
      }
    }
  }

  void invalidate() {
    std::lock_guard lock(mutex);
    ++revision;
    job.reset();
    done.reset();
    if (!changed) refreshAt = Clock::now() + 45ms;
    changed = true;
    ready.notify_all();
  }

  const std::string& text(const fs::path& path) {
    if (auto i = nativeOverlay.find(path); i != nativeOverlay.end()) return i->second;
    if (auto i = overlay.find(path); i != overlay.end()) return i->second;
    if (auto i = disk.find(path); i != disk.end()) return i->second;
    try {
      return disk.emplace(path, contents(path)).first->second;
    } catch (const Error&) {
      return disk[path];
    }
  }

  std::string uri(const fs::path& path) const {
    if (auto i = nativeOpen.find(path); i != nativeOpen.end()) return i->second.uri;
    auto it = open.find(path);
    return it == open.end() ? fileUri(path) : it->second.uri;
  }

  Json range(const fs::path& path, const Location& loc) {
    int line = std::max(loc.line - 1, 0);
    auto at = [&](int column) {
      auto p = position(text(path), line, column - 1, false);
      return Json{{"line", line}, {"character", p.units}};
    };
    return Json{{"start", at(loc.column)}, {"end", at(loc.endColumn)}};
  }

  fs::path resolve(const std::string& name) const {
    if (name.empty()) return {};
    return name.starts_with("file://") ? file(name) : resolved(root / fromUtf8(name));
  }

  Paths paths(const Json& config) const {
    Paths result;
    for (auto& item : config.array())
      if (auto path = resolve(item.str()); !path.empty()) result.insert(std::move(path));
    return result;
  }

  // Only the compiler's own library is searched implicitly, beside the VG declarations.
  Paths libraryFiles(const char* extension) const {
    Paths result;
    std::error_code error;
    for (fs::directory_iterator i(defaults.library, error), end; i != end && !error; i.increment(error))
      if (i->path().extension() == extension && i->is_regular_file(error)) result.insert(resolved(i->path()));
    return result;
  }

  void add(const fs::path& source, const Json& config, bool standalone = false) {
    auto& entry = entries.emplace_back();
    entry.standalone = standalone;
    auto& options = entry.options = defaults;
    options.source = source;
    auto apply = [&](const Json& s) {
      auto& target = s["target"].str();
      if (target == "vulkan" || target == "native") options.target = target;
      if (!s["exports"].null()) {
        options.exports.clear();
        for (auto& name : s["exports"].array()) options.exports.push_back(name.str());
      }
    };
    apply(settings);
    apply(config);
  }

  void configure(const Json& config) {
    editsOnly = false;
    settings = config;
    entries.clear();
    candidates.clear();
    bridges.clear();
    libraryIndexes.clear();
    sources.clear();
    librarySources = libraryFiles(".cpp");
    auto configured = [&](const Json& option) {
      auto path = resolve(option.object() ? option["entry"].str() : option.str());
      if (path.empty()) return;
      add(path, option);
      auto& e = entries.back();
      // Shared defaults apply only to explicitly selected programs. Attaching one host
      // to every discovered example would make even a single C++ query parse them all.
      e.native = paths(option["native"].null() ? settings["native"] : option["native"]);
      e.hosts = paths(option["hosts"].null() ? settings["hosts"] : option["hosts"]);
      sources.insert(e.native.begin(), e.native.end());
      sources.insert(e.hosts.begin(), e.hosts.end());
    };
    for (auto& option : settings["entries"].array()) configured(option);
    if (entries.empty()) configured(settings["entry"]);
    automatic = entries.empty();
    discovered = false;
    invalidate();
  }

  void modified(const fs::path& path, bool candidate) {
    disk.erase(path);
    libraryIndexes.clear();
    for (auto& entry : entries)
      if (entry.uses(path)) entry.dirty = true;
    if (candidate && automatic && path.extension() == ".vg" && path.parent_path() != defaults.library)
      candidates.insert(path);
    invalidate();
  }

  bool nativeFile(const fs::path& path) const {
    return sources.contains(path) || librarySources.contains(path) ||
           among(path.extension(), ".c", ".cc", ".cpp", ".cxx", ".C", ".h", ".hh", ".hpp", ".hxx");
  }

  void nativeModified(const fs::path& path) {
    disk.erase(path);
    bridges.erase(path);
    if (path.parent_path() == defaults.library && path.extension() == ".cpp") {
      if (nativeOverlay.contains(path) || fs::is_regular_file(path)) librarySources.insert(path);
      else librarySources.erase(path);
    }
  }

  void notify(string_view method, const Json& params) {
    if (method == "workspace/didChangeConfiguration") {
      auto& s = params["settings"];
      return configure(s["vg"].object() ? s["vg"] : s);
    }
    if (method == "workspace/didChangeWatchedFiles") {
      for (auto& item : params["changes"].array()) {
        auto path = file(item["uri"].str());
        if (path.empty() || open.contains(path) || nativeOpen.contains(path)) continue;
        if (nativeFile(path)) nativeModified(path);
        else editsOnly = false, modified(path, true);
      }
      return;
    }
    auto& doc = params["textDocument"];
    auto& name = doc["uri"].str();
    auto path = file(name);
    if (path.empty()) return;
    bool native = nativeFile(path);
    auto& buffers = native ? nativeOverlay : overlay;
    auto& docs = native ? nativeOpen : open;
    auto version = doc["version"].integer();
    if (method == "textDocument/didOpen") {
      docs[path] = {name, version};
      buffers[path] = doc["text"].str();
    } else if (method == "textDocument/didSave") {
      if (docs.contains(path) && !params["text"].null()) buffers[path] = params["text"].str();
      if (!native) saved = true;
    } else if (method == "textDocument/didClose") {
      docs.erase(path);
      buffers.erase(path);
    } else if (method == "textDocument/didChange") {
      if (!docs.contains(path) || docs.at(path).version >= version) return;
      auto& content = buffers.at(path);
      for (auto& change : params["contentChanges"].array()) {
        auto& r = change["range"];
        auto& replacement = change["text"].str();
        if (r.null()) content = replacement;
        else {
          auto start = position(content, r["start"]).byte, end = position(content, r["end"]).byte;
          if (start <= end) content.replace(start, end - start, replacement);
        }
      }
      docs.at(path).version = version;
    } else return;
    if (native) return nativeModified(path);
    if (method != "textDocument/didChange") editsOnly = false;
    modified(path, method != "textDocument/didChange");
  }

  void publish() {
    // A change can arrive during an index update. Fold it in before sending results for any file,
    // including closed dependencies for which there is no document version on the wire.
    deferred = pendingEdit();
    if (deferred) return;
    std::map<fs::path, Array> reports;
    for (auto& [path, doc] : open) reports[path];
    for (auto& e : entries) {
      if (!e.active) continue;
      auto report = [&](const Diagnostic& problem, int severity = 1) {
        auto path = problem.path.empty() ? e.options.source : fromUtf8(problem.path);
        reports[path].push_back({{"range", range(path, problem)}, {"severity", severity}, {"code", problem.code},
                                 {"source", "VG (" + e.label(root) + ")"}, {"message", problem.message},
                                 {"data", e.settings()}});
      };
      if (!e.checked) {
        for (auto& problem : e.index.diagnostics) report(problem);
      } else {
        if (e.problem) report(*e.problem);
        for (auto& warning : e.warnings) report(warning, 2);
      }
    }
    for (auto& [path, old] : published)
      if (!reports.contains(path) || old != uri(path))
        send({{"jsonrpc", "2.0"}, {"method", "textDocument/publishDiagnostics"},
              {"params", Json{{"uri", old}, {"diagnostics", Array{}}}}});
    published.clear();
    for (auto& [path, diagnostics] : reports) {
      published[path] = uri(path);
      Json::Object params{{"uri", published[path]}, {"diagnostics", std::move(diagnostics)}};
      if (open.contains(path)) params["version"] = open.at(path).version;
      send({{"jsonrpc", "2.0"}, {"method", "textDocument/publishDiagnostics"}, {"params", std::move(params)}});
    }
  }

  void index(Entry& e, bool incremental) {
    auto options = e.options;
    options.overlay = &overlay;
    options.dependencies = &e.files;
    e.files.clear();
    e.checked = e.dirty = false;
    e.problem.reset();
    e.warnings.clear();
    try {
      auto source = sourceText(options.source, options);
      e.index.update(source, options, incremental);
    } catch (const Error& problem) {
      e.index = SemanticIndex();
      e.index.diagnostics.push_back(problem);
    }
    e.indexed = true;
    // Discovery considers an unreadable entry a possible program. When the user
    // repairs it, reuse the index's tokens to promote or retire the candidate.
    if (automatic && open.contains(options.source) && options.source.parent_path() != defaults.library &&
        e.index.program) e.standalone = !*e.index.program;
    ++e.updates;
  }

  // Inspect the import closure first for automatic discovery. Opening one example in a folder of
  // examples should not run the parser or the optimizer on every other program.
  void update(Entry& e, bool hasProgram) {
    auto usesOpenFile = [&] {
      return std::ranges::any_of(open, [&](auto& item) {
        return (e.standalone || item.first.parent_path() != defaults.library) && e.uses(item.first);
      });
    };
    // A prelude file is shared by every program. Merely viewing it must not activate them all.
    if (open.empty() || (automatic && !e.standalone && !hasProgram)) {
      if (e.active) e.index = SemanticIndex(), e.indexed = false;
      e.active = false;
      return;
    }
    auto options = e.options;
    options.overlay = &overlay;
    bool modified = e.dirty;
    if (automatic && e.dirty && !e.active && !open.contains(options.source)) {
      auto trace = [&](const fs::path& source, std::vector<fs::path>& files) {
        Compilation compilation;
        auto input = options;
        input.dependencies = &files;
        try {
          traceImports(source, input);
        } catch (const Error&) {
          // The attempted reads are enough to decide whether this entry is relevant.
        }
      };
      if (prelude.empty()) trace(resolved(options.library) / "prelude.vg", prelude);
      e.files = prelude;
      trace(options.source, e.files);
      if (e.indexed) e.index = SemanticIndex();
      e.indexed = false;
      e.dirty = false;
      e.checked = false;
      e.problem.reset();
      e.warnings.clear();
    }
    if (automatic && !usesOpenFile() && !e.dirty) {
      if (e.active) e.index = SemanticIndex(), e.indexed = false;
      e.active = false;
      return;
    }
    if (!modified && e.active) return;
    index(e, editsOnly);
    e.active = !automatic || usesOpenFile();
    if (!e.active) e.index = SemanticIndex(), e.indexed = false;
  }

  void discoverEntries() {
    if (!automatic || discovered || root.empty()) return;
    discovered = true;
    try {
      for (auto& source : discover(root, overlay)) add(source, {});
    } catch (const fs::filesystem_error&) {
      // Explicitly opened files remain usable in a partially inaccessible directory.
    }
  }

  void refresh() {
    if (!changed) return;
    refreshAt = Clock::time_point::max();
    changed = false;
    disk.clear();
    prelude.clear();
    bool hasProgram = std::ranges::any_of(open, [&](auto& item) { return item.first.parent_path() != defaults.library; });
    if (hasProgram) discoverEntries();
    for (auto& source : candidates) {
      bool found = (overlay.contains(source) || fs::is_regular_file(source)) && isEntry(source, overlay);
      auto match = [&](auto& e) { return e.options.source == source; };
      if (!found) std::erase_if(entries, [&](auto& e) { return match(e) && !e.standalone; });
      else if (!std::ranges::any_of(entries, match)) add(source, {});
      else for (auto& e : entries)
        if (match(e)) e.standalone = false;
    }
    candidates.clear();
    for (auto& e : entries)
      if (!e.standalone) update(e, hasProgram);
    if (automatic) {
      auto linked = [&](const fs::path& path) {
        return std::ranges::any_of(entries, [&](auto& e) { return !e.standalone && e.active && e.uses(path); });
      };
      std::set<fs::path> detached;
      for (auto& [path, doc] : open)
        if (!linked(path)) detached.insert(path);
      std::erase_if(entries, [&](auto& e) { return e.standalone && !detached.contains(e.options.source); });
      for (auto& path : detached) {
        if (!std::ranges::any_of(entries, [&](auto& e) { return e.options.source == path; })) add(path, {}, true);
      }
      for (auto& e : entries)
        if (e.standalone) update(e, hasProgram);
    }
    Batch batch{revision, {}, {}, {}};
    for (size_t i = 0; i < entries.size(); ++i) {
      auto& e = entries[i];
      if (e.active && !e.checked && !e.standalone) batch.work.emplace_back(i, e.options);
    }
    if (!batch.work.empty()) {
      batch.overlay = overlay;
      std::lock_guard lock(mutex);
      checkAt = Clock::now() + (saved ? 0ms : 900ms);
      job = std::move(batch);
      ready.notify_all();
    }
    saved = false;
    editsOnly = true;
    publish();
  }

  const Bridge& nativeSource(const fs::path& path) {
    auto [it, fresh] = bridges.try_emplace(path);
    if (fresh) it->second = bridge(utf8(path), text(path));
    return it->second;
  }

  std::vector<Location> nativeLocations(const Entry& e, const Symbol& symbol) {
    std::vector<Location> result;
    if (symbol.native) {
      for (auto& path : symbol.library ? librarySources : e.native)
        for (auto& [name, loc] : nativeSource(path).definitions)
          if (name == symbol.native->symbol) result.push_back(loc);
    } else if (symbol.exported) {
      for (auto& path : e.hosts)
        for (auto& [name, loc] : nativeSource(path).calls)
          if (name == symbol.name) result.push_back(loc);
    }
    return result;
  }

  std::vector<Location> references(const Entry& e, const Symbol& symbol, bool declaration) {
    auto& d = symbol.definition;
    auto result = e.index.references(d.path, d.line, d.column, declaration);
    if (symbol.exported || (symbol.native && declaration)) {
      auto locations = nativeLocations(e, symbol);
      if (symbol.exported || locations.size() == 1) result.insert(result.end(), locations.begin(), locations.end());
    }
    return result;
  }

  // A library implementation can be opened on its own, with no program importing it.
  Entry& libraryIndex(const fs::path& path) {
    auto [it, fresh] = libraryIndexes.try_emplace(path);
    auto& e = it->second;
    if (fresh) {
      e.options = defaults;
      e.options.source = path;
      index(e, false);
    }
    return e;
  }

  std::vector<Location> reverse(const fs::path& path, int line, int column, bool refs, bool declaration) {
    std::vector<Location> result;
    bool library = librarySources.contains(path);
    if (!library && !sources.contains(path)) return result;
    auto& native = nativeSource(path);
    auto at = [&](const auto& items) -> string_view {
      for (auto& [name, loc] : items)
        if (loc.line == line && loc.column <= column && column < loc.endColumn) return name;
      return {};
    };
    auto abi = at(native.definitions), call = at(native.calls);
    if (abi.empty() && call.empty()) return result;

    auto match = [&](Entry& e) {
      // A native-only query loads the relevant VG index on demand. It does not activate
      // any program for diagnostics or enqueue a background check.
      if (!e.indexed || e.dirty) index(e, false);
      for (auto& s : e.index.interfaces()) {
        if (s.native) {
          if (s.native->symbol != abi || !(s.library ? library : e.native.contains(path)) ||
              nativeLocations(e, s).size() != 1) continue;
        } else if (!s.exported || s.name != call || !e.hosts.contains(path)) continue;
        if (!refs) result.push_back(s.definition);
        else {
          auto uses = references(e, s, declaration);
          result.insert(result.end(), uses.begin(), uses.end());
        }
      }
    };
    for (auto& e : entries)
      if ((library && (e.active || (!automatic && refs))) ||
          (!abi.empty() && e.native.contains(path)) || (!call.empty() && e.hosts.contains(path))) match(e);
    if (library && result.empty() && !abi.empty())
      for (auto& source : libraryFiles(".vg")) match(libraryIndex(source));
    return result;
  }

  Json query(string_view method, const Json& params) {
    Array result;
    if (method == "vg/stats") {
      for (auto& e : entries) {
        auto& stats = e.index.stats;
        auto fields = e.settings();
        fields.insert({{"files", stats.files}, {"declarations", stats.declarations}, {"functions", stats.functions},
                       {"updates", e.updates}, {"checks", e.checks}, {"active", e.active}, {"standalone", e.standalone}});
        result.push_back(std::move(fields));
      }
      return Json{{"entries", std::move(result)}, {"revision", revision}};
    }
    auto path = file(params["textDocument"]["uri"].str());
    auto& at = params["position"];
    if (path.empty()) return {};
    if (nativeFile(path) && !sources.contains(path) && !librarySources.contains(path)) return Array{};
    auto source = utf8(path);
    int line = at["line"].integer() + 1;
    int column = position(text(path), at).points + 1;
    std::set<std::string> seen;
    auto location = [&](const Location& where) {
      if (where.path.empty()) return;
      auto target = fromUtf8(where.path);
      Json item{{"uri", uri(target)}, {"range", range(target, where)}};
      if (seen.insert(item.dump()).second) result.push_back(std::move(item));
    };
    std::string hover;
    Json token;
    bool refs = method == "textDocument/references";
    bool declaration = params["context"]["includeDeclaration"].flag();
    if (nativeFile(path)) {
      if (refs || method == "textDocument/definition")
        for (auto& item : reverse(path, line, column, refs, declaration)) location(item);
      return result;
    }
    auto visit = [&](Entry& e) {
      if (method == "textDocument/completion") {
        for (auto& s : e.index.completion(source, line, column)) {
          if (!seen.insert(s.name + "\n" + s.detail).second) continue;
          int kind = s.kind == "function" ? 3 : s.kind == "field" ? 5 : s.kind == "struct" ? 22 :
                     s.kind == "constant" ? 21 : s.kind == "keyword" ? 14 : 6;
          result.push_back({{"label", s.name}, {"detail", s.detail}, {"kind", kind}});
        }
      } else if (auto symbol = e.index.lookup(source, line, column)) {
        if (method == "textDocument/definition") location(symbol->definition);
        else if (refs) {
          for (auto& ref : references(e, *symbol, declaration)) location(ref);
        } else if (method == "textDocument/implementation") {
          if (!symbol->native) return;
          auto definitions = nativeLocations(e, *symbol);
          if (definitions.size() == 1) location(definitions.front());
        } else {
          if (!hover.empty()) hover += "\n\n";
          hover += e.label(root) + "\n" + symbol->detail;
          if (!symbol->definition.path.empty()) hover += "\n" + symbol->definition.path + ":" +
              std::to_string(symbol->definition.line);
          if (symbol->native) {
            hover += "\n" + symbol->native->prototype;
            auto definitions = nativeLocations(e, *symbol);
            if (definitions.empty()) hover += "\nImplementation source unavailable or no matching definition";
            else if (definitions.size() > 1) hover += "\nAmbiguous implementation: multiple native definitions";
            else hover += "\nImplementation: " + definitions.front().path + ":" + std::to_string(definitions.front().line);
          }
          token = range(path, symbol->occurrence);
        }
      }
    };
    bool linked = false;
    for (auto& e : entries)
      if (e.active && e.uses(path)) visit(e), linked = true;
    if (!linked && path.parent_path() == defaults.library && path.extension() == ".vg") visit(libraryIndex(path));
    if (method != "textDocument/hover") return result;
    if (hover.empty()) return {};
    return Json{{"contents", Json{{"kind", "plaintext"}, {"value", hover}}}, {"range", token}};
  }

  bool cancelled(const Json& id, bool finish) {
    std::lock_guard lock(mutex);
    auto it = requests.find(id.dump());
    if (it == requests.end()) return false;
    bool cancel = it->second;
    if (finish) requests.erase(it);
    return cancel;
  }

  void handle(const Json& message) {
    auto& method = message["method"].str();
    auto& params = message["params"];
    auto& id = message["id"];
    if (message.null()) return error({}, -32700, "Parse error");
    if (id.null()) {
      if (initialized && !shutdown) notify(method, params);
      return;
    }
    Json result;
    int code = 0;
    std::string reason;
    try {
      if (method == "initialize" && !initialized) {
        initialized = true;
        root = file(params["rootUri"].str());
        if (root.empty() && !params["workspaceFolders"].array().empty())
          root = file(params["workspaceFolders"].array().front()["uri"].str());
        configure(params["initializationOptions"]);
        Array files;
        auto paths = sources;
        paths.insert(librarySources.begin(), librarySources.end());
        for (auto& path : paths) files.emplace_back(fileUri(path));
        Json sync{{"openClose", true}, {"change", 2}, {"save", Json{{"includeText", true}}}};
        Json capabilities{{"positionEncoding", "utf-16"}, {"textDocumentSync", sync}, {"hoverProvider", true},
                          {"definitionProvider", true}, {"referencesProvider", true}, {"implementationProvider", true},
                          {"experimental", Json{{"vgSources", std::move(files)}}},
                          {"completionProvider", Json{{"triggerCharacters", Array{"."}}}}};
        result = Json{{"capabilities", capabilities}, {"serverInfo", Json{{"name", "VG"}}}};
      } else if (!initialized) code = -32002, reason = "Server not initialized";
      else if (shutdown) code = -32600, reason = "Server has shut down";
      else if (method == "shutdown") {
        invalidate();
        shutdown = true;
        changed = false;
        refreshAt = Clock::time_point::max();
      } else if (among(method, "vg/stats", "textDocument/completion", "textDocument/references",
                       "textDocument/definition", "textDocument/implementation", "textDocument/hover")) {
        if (!cancelled(id, false)) refresh();
        if (!cancelled(id, false)) result = query(method, params);
        if (method != "vg/stats" && pendingEdit()) code = -32801, reason = "Content modified";
      } else code = -32601, reason = "Method not found";
    } catch (const std::exception& e) {
      code = -32603;
      reason = e.what();
    }
    if (cancelled(id, true)) return error(id, -32800, "Request cancelled");
    if (code) return error(id, code, reason);
    send({{"jsonrpc", "2.0"}, {"id", id}, {"result", result}});
  }

  int serve() {
    for (;;) {
      std::unique_lock lock(mutex);
      if (!incoming.empty()) {
        auto message = std::move(incoming.front());
        incoming.pop_front();
        if (message["method"].str() == "exit") {
          stopping = true;
          ready.notify_all();
          return shutdown ? 0 : 1;
        }
        lock.unlock();
        try {
          handle(message);
        } catch (const std::exception& e) {
          std::cerr << "vg lsp: " << e.what() << '\n';
        }
      } else if (done) {
        for (auto& [i, result] : done->results) {
          auto& e = entries[i];
          e.checked = true;
          ++e.checks;
          e.problem = std::move(result.error);
          e.warnings = std::move(result.warnings);
        }
        done.reset();
        lock.unlock();
        publish();
      } else if (!changed && deferred && !shutdown) {
        lock.unlock();
        publish();
      } else if (!changed) ready.wait(lock);
      else if (Clock::now() < refreshAt) ready.wait_until(lock, refreshAt);
      else {
        lock.unlock();
        try {
          refresh();
        } catch (const std::exception& e) {
          std::cerr << "vg lsp: " << e.what() << '\n';
        }
      }
    }
  }
};
}

int lsp(const Options& defaults) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  std::cin.tie(nullptr);
  Server server;
  server.defaults = defaults;
  pthread_attr_t deep;
  pthread_attr_init(&deep);
  pthread_attr_setstacksize(&deep, 64 << 20);
  pthread_t worker;
  int failed = pthread_create(&worker, &deep, [](void* data) -> void* {
    static_cast<Server*>(data)->checkPrograms();
    return nullptr;
  }, &server);
  pthread_attr_destroy(&deep);
  if (failed) throw Error("Cannot start the VG checker");
  std::thread reader(&Server::read, &server);
  int result = server.serve();
  reader.join();
  pthread_join(worker, nullptr);
  return result;
}
}
