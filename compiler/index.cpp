#include "index.hpp"

#include <set>

#include "check.hpp"
#include "files.hpp"
#include "parser.hpp"

namespace vg {
namespace {
// Token strings belong to this file, independent of the entry that imports it.
struct File {
  Compilation memory;
  std::string text;
  std::vector<Token> words;

  File(string_view source, const SourceFile* file) : text(source), words(tokenize(source, file)) {
    for (auto& token : words) token.file = nullptr;
    memory.detach();
  }
};
using FilesByPath = std::map<std::string, std::shared_ptr<File>, std::less<>>;
using Tokens = std::span<const Token>;

struct Graph {
  Compilation metadata;  // SourceFile objects, shared until the imports change.
  std::vector<std::filesystem::path> dependencies;
};

struct Revision : TokenCache {
  struct Head {
    std::string internal, name, detail;
    bool gpu;
    std::optional<NativeDeclaration> native;
    bool exported;
  };
  Compilation memory;
  std::shared_ptr<Graph> graph;
  FilesByPath files;
  Source source;
  Bindings bindings;
  std::map<int, Head> functions;
  std::optional<Parser> parser;
  std::vector<std::string> exports;
  const FilesByPath* previous = nullptr;
  IndexStats* stats = nullptr;

  std::vector<Token> lex(string_view text, const SourceFile* file) override {
    auto& own = files[show(file->path)];
    auto found = previous->find(file->path);
    if (found != previous->end() && found->second->text == text) own = found->second;
    else if (!own || own->text != text) ++stats->files, own = std::make_shared<File>(text, file);
    auto words = own->words;
    for (auto& t : words) t.file = file;
    return words;
  }
};

Location location(const Token& t) { return {show(t.file->path), t.line, t.column, t.column + t.width()}; }

std::string spelling(Type type) {
  if (type == I32) return "int";
  if (type == F32) return "float";
  if (!type->element || type == DEPTH) return show(type);
  return join(type->name, "<", spelling(type->element), type->rank > 1 && !type->image() ? join(", ", type->rank) : "", ">");
}

bool sameTokens(Tokens a, Tokens b) {
  return std::ranges::equal(a, b, [](auto& x, auto& y) {
    return (x.text.data() == y.text.data() || x.text == y.text) &&
           (x.file == y.file || x.file->path == y.file->path);
  });
}

// Reuse the parser's frozen declaration environment only if all non-body tokens
// match in order. Map its token numbers to the new source as body lengths change.
struct Positions {
  std::map<int, int> shifts{{0, 0}};
  int operator()(int at) const { return at + std::prev(shifts.upper_bound(at))->second; }

  bool match(const Revision& old, const Revision& next) {
    const auto& a = old.source;
    const auto& b = next.source;
    if (a.root != b.root || a.library != b.library || a.files.rows != b.files.rows || old.exports != next.exports)
      return false;
    Tokens before = a.tokens, after = b.tokens;
    int i = 0, j = 0;
    for (auto& d : old.bindings.declarations) {
      if (!d.end || before[d.at].file->library) continue;
      if (d.start - i > int(after.size()) - j) return false;
      if (!sameTokens(before.subspan(i, d.start - i), after.subspan(j, d.start - i))) return false;
      j += d.start - i;
      const int start = j;
      for (int level = 1; level;) {
        if (j == int(after.size())) return false;
        auto word = after[j++].text;
        level += (word == "{") - (word == "}");
      }
      if (old.bindings.formulas && !sameTokens(before.subspan(d.start, d.end - d.start), after.subspan(start, j - start)))
        return false;
      i = d.end;
      if (shifts.rbegin()->second != j - i) shifts[i] = j - i;
    }
    return sameTokens(before.subspan(i), after.subspan(j));
  }
};

struct Definition {
  int at, end;
  std::string id, name, detail, kind;
  int interfaceIndex = -1;
};
struct Reference {
  int at;
  std::string id;
};

struct Scope {
  std::vector<Definition> names;
  std::vector<Reference> uses;
  std::vector<std::string> operators;

  const Definition* local(string_view name, int at) const {
    for (auto& d : names)
      if (d.name == name && d.at <= at && at < d.end) return &d;
    return nullptr;
  }
  const Definition* find(string_view key) const {
    for (auto& d : names)
      if (d.id == key) return &d;
    return nullptr;
  }
  string_view key(int at) const {
    for (auto& d : names)
      if (d.at == at) return d.id;
    for (auto& ref : uses)
      if (ref.at == at) return ref.id;
    return {};
  }
};

// The names and uses below are relative to the start of the body. They never
// retain pointers into a parser, including the parser that selected an overload.
struct Body {
  int start, end;
  std::string id, name, internal;
  bool gpu;
  Scope scope = {};
  std::optional<Error> error = {};
  Tokens words(Tokens all) const { return all.subspan(start, end - start); }
};

std::string signature(string_view name, const Parser& parser) {
  auto& s = parser.signatures.at(name);
  auto result = join(s.stage, " ", spelling(s.result), " ", parser.title(name), "(");
  auto modes = parser.externals.find(name);
  if (modes) result = "extern " + result;
  for (size_t i = 0; i < s.params.size(); ++i) {
    auto p = s.params[i];
    if (i) result += ", ";
    if (modes && !modes->at(i).empty())
      result += modes->at(i) == "read" ? "in " : modes->at(i) == "write" ? "out " : "inout ";
    result += join(spelling(p->type), " ", parser.writable.at(name).has(p->name) ? "&" : "", p->name);
  }
  return result + ")";
}

struct View {
  std::shared_ptr<Revision> revision;
  Scope globals;
  std::vector<Symbol> interfaces;
  std::map<int, std::string> overloads;
  std::vector<Body> bodies;
  std::map<string_view, std::pair<int, int>> ranges;
  bool renamed = false;

  Tokens tokens() const { return revision->source.tokens; }
  // Replacing an open file with the same leading imports preserves the order
  // and ownership of the remaining tokens. Otherwise let Modules resolve it.
  bool edit(Revision& next, const Overlay& edits) const {
    if (renamed) return false;  // The parser gave a library record a private name.
    std::map<int, std::pair<int, std::vector<Token>>> patches;
    for (auto& [path, text] : edits) {
      auto name = utf8(path);
      auto file = revision->files.find(name);
      if (file == revision->files.end() || file->second->text == text) continue;
      auto range = ranges.find(name);
      if (range == ranges.end()) return false;
      auto [first, end] = range->second;
      auto source = tokens()[first].file;
      if (source->library) return false;
      auto words = next.lex(text, source);
      auto& old = file->second->words;
      size_t from = 0;
      while (old[from].text == "import") {
        if (from + 3 >= words.size()) return false;
        for (int i = 0; i < 3; ++i, ++from)
          if (old[from].text != words[from].text) return false;
      }
      if (words[from].text == "import") return false;
      words.erase(words.begin(), words.begin() + from);
      if (!tokens()[end - 1].text.empty()) words.pop_back();
      patches[first] = {end, std::move(words)};
    }
    next.graph = revision->graph;
    next.files.insert(revision->files.begin(), revision->files.end());
    auto& s = revision->source;
    next.source = {s.root, s.files, {}, s.library};
    auto& words = next.source.tokens;
    words.reserve(s.tokens.size() + 1024);
    int from = 0;
    for (auto& [first, patch] : patches) {
      words.insert(words.end(), s.tokens.begin() + from, s.tokens.begin() + first);
      words.insert(words.end(), patch.second.begin(), patch.second.end());
      from = patch.first;
    }
    words.insert(words.end(), s.tokens.begin() + from, s.tokens.end());
    return true;
  }
  void define(Scope& scope, const Bindings::Declaration& d, int offset, int end, string_view owner = {}) {
    auto name = tokens()[d.at].text;
    auto id = !owner.empty() ? join(owner, ":", d.at - offset) :
              d.record.empty() ? show(name) : join(d.record, ".", name);
    auto prefix = d.steady ? "steady " : d.kind == "constant" ? "const " : "";
    auto detail = d.type ? join(prefix, spelling(d.type), " ", name) : join("struct ", name);
    scope.names.push_back({d.at - offset, end - offset, id, show(name), detail, show(d.kind)});
  }
  void refer(Scope& scope, int at, int offset, string_view record, int target) {
    if (at < offset || at >= int(tokens().size())) return;
    auto name = tokens()[at].text;
    auto local = record.empty() ? scope.local(name, at - offset) : nullptr;
    auto id = target ? overloads.at(target) : local ? local->id : record.empty() ? show(name) : join(record, ".", name);
    scope.uses.push_back({at - offset, std::move(id)});
  }

  void collect(const Revision& headers, const Positions& position, const Overlay* open) {
    auto words = tokens();
    for (int i = 0, end; i < int(words.size()); i = end) {
      end = i + 1;
      while (end < int(words.size()) && words[end].file == words[i].file) ++end;
      if (!words[i].text.empty()) ranges[words[i].file->path] = {i, end};
    }
    const auto& parser = *headers.parser;
    int start = 0, end = 0;
    bool collectBody = false;
    for (auto d : headers.bindings.declarations) {
      d.at = position(d.at);
      if (d.kind == "function") {
        auto& [internal, name, detail, gpu, native, exported] = headers.functions.at(d.start);
        auto id = join(words[d.at].file->library ? "lib:" : "", detail);
        start = position(d.start), end = position(d.end);
        overloads.emplace(start, id);
        globals.names.push_back({d.at, 0, id, name, detail, "function"});
        if (native || exported) {
          globals.names.back().interfaceIndex = int(interfaces.size());
          auto place = location(words[d.at]);
          interfaces.push_back({name, detail, "function", place, place, native, words[d.at].file->library, exported});
        }
        // Library CPU wrappers can themselves be the callers of native services.
        collectBody = end && (!gpu || !words[d.at].file->library ||
                              (open && open->contains(fromUtf8(words[d.at].file->path))));
        if (collectBody) bodies.push_back({start, end, id, name, internal, gpu});
      } else if (d.kind == "parameter") {
        if (collectBody) define(bodies.back().scope, d, start, end, bodies.back().id);
      } else {
        if (d.kind == "struct" && !words[d.at].file->library && parser.libraryRecords.has(words[d.at].text))
          renamed = true;
        define(globals, d, 0, 0);
      }
    }
    if (auto loops = parser.signatures.find(""))
      bodies.push_back({position(loops->start), int(words.size()), "@loops", "", "", true});
    for (auto& r : headers.bindings.references)
      refer(globals, position(r.at), 0, r.record, position(r.target));
  }

  const Body* body(int at) const {
    for (auto& b : bodies)
      if (b.start <= at && at < b.end) return &b;
    return nullptr;
  }
  int cursor(string_view path, int line, int column) const {
    auto found = ranges.find(path);
    if (found == ranges.end()) return -1;
    auto [begin, end] = found->second;
    auto words = tokens();
    auto it = std::lower_bound(words.begin() + begin, words.begin() + end, std::pair{line, column},
      [](auto& token, auto point) { return std::pair{token.line, token.column + token.width()} <= point; });
    return it == words.begin() + end ? -1 : int(it - words.begin());
  }

  std::pair<const Definition*, int> find(int at) const {
    if (at < 0) return {};
    if (auto b = body(at)) {
      auto id = b->scope.key(at - b->start);
      if (auto d = b->scope.find(id)) return {d, b->start};
      return {globals.find(id), 0};
    }
    for (auto& b : bodies)
      if (at < b.start) {
        for (auto& d : b.scope.names) {
          if (d.at >= 0) break;
          if (d.at + b.start == at) return {&d, b.start};
        }
        break;
      }
    return {globals.find(globals.key(at)), 0};
  }
};

// A changed overload family also affects failed lookups. Count names in the
// original tokens, including names past the first error. A GPU callee can be
// specialized, expanded, or change whether a launch is required.
std::vector<Body*> invalidate(View& next, View& old, bool sameHeaders) {
  std::map<string_view, Body*> previous;
  for (auto& b : old.bodies) previous.emplace(b.id, &b);
  std::set<std::string, std::less<>> changed;
  bool all = !old.revision;
  if (!all && !sameHeaders) {
    auto declarations = [&](const View& view, int difference, auto& families) {
      std::vector<string_view> other;
      auto words = view.tokens();
      int first = 0;
      for (auto& b : view.bodies) {
        if (b.name.empty()) break;
        int begin = b.start - 1;
        while (begin > first && !among(words[begin - 1].text, "}", ";")) --begin;
        for (int i = first; i < begin; ++i) other.push_back(words[i].text);
        first = b.end;
        families[b.id] += difference;
      }
      for (int i = first; i < int(words.size()); ++i) other.push_back(words[i].text);
      return other;
    };
    std::map<std::string, int> families;
    auto before = declarations(old, -1, families);
    all = before != declarations(next, 1, families) || next.revision->bindings.formulas ||
          old.revision->bindings.formulas || old.revision->source.root != next.revision->source.root;
    for (auto view : {&old, &next})
      for (auto& b : view->bodies)
        if (families[b.id]) changed.insert(b.name);
  }
  std::set<Body*> dirty;
  auto touch = [&](Body& b) {
    dirty.insert(&b);
    if (b.gpu) changed.insert(b.name);
  };
  for (auto& b : next.bodies) {
    auto it = previous.find(b.id);
    if (all || it == previous.end() || it->second->error ||
        !sameTokens(it->second->words(old.tokens()), b.words(next.tokens()))) touch(b);
    // Equivalent spellings such as Array<int> and Array<int,1> can shift earlier
    // parameters relative to the body. Their IDs also contain those offsets.
    else if (!sameHeaders && (b.scope.names.size() > it->second->scope.names.size() ||
             !std::equal(b.scope.names.begin(), b.scope.names.end(), it->second->scope.names.begin(),
                         [](auto& a, auto& previous) { return a.at == previous.at; })))
      dirty.insert(&b);
  }
  if (!changed.empty() && dirty.size() < next.bodies.size()) {
    std::map<string_view, std::vector<Body*>> users;
    for (auto& b : next.bodies)
      if (!dirty.contains(&b)) {
        for (auto& word : b.words(next.tokens())) users[word.text].push_back(&b);
        for (auto& name : previous.at(b.id)->scope.operators) users[name].push_back(&b);
      }
    while (!changed.empty()) {
      auto name = changed.extract(changed.begin());
      auto word = string_view(name.value());
      if (auto found = users.find(word); found != users.end())
        for (auto b : found->second)
          if (!dirty.contains(b)) touch(*b);
    }
  }
  std::vector<Body*> result;
  for (auto& b : next.bodies) {
    if (dirty.contains(&b)) result.push_back(&b);
    else b.scope = std::move(previous.at(b.id)->scope);
  }
  return result;
}
}

struct SemanticIndex::State {
  std::shared_ptr<Revision> headers;
  View view;

  void update(string_view program, Options options, SemanticIndex& index, bool editsOnly) {
    auto revision = std::make_shared<Revision>();
    revision->exports = options.exports;
    FilesByPath empty;
    revision->previous = view.revision ? &view.revision->files : headers ? &headers->files : &empty;
    revision->stats = &index.stats;
    auto remember = [&] {
      if (!options.dependencies) return;
      auto& graph = revision->graph ? revision->graph : view.revision->graph;
      auto& deps = graph->dependencies;
      options.dependencies->insert(options.dependencies->end(), deps.begin(), deps.end());
    };
    bool edited = false;
    if (editsOnly && options.overlay && view.revision) {
      try {
        edited = view.edit(*revision, *options.overlay);
      } catch (const Error&) {
        // A simultaneous edit may have removed this dependency. Only the new graph can tell.
        revision->files.clear();
      }
    }
    try {
      if (!edited) {
        // Reuse work already done, but retain only files visited in the new import graph.
        FilesByPath available = std::move(revision->files);
        if (!available.empty()) {
          available.insert(revision->previous->begin(), revision->previous->end());
          revision->previous = &available;
        }
        revision->graph = std::make_shared<Graph>();
        auto input = options;
        input.cache = revision.get();
        input.dependencies = &revision->graph->dependencies;
        revision->source = sourceTokens(program, input);
        revision->graph->metadata.detach();
      }
    } catch (const Error&) {
      index.program.reset();
      remember();  // A lexical error does not close the edited file.
      throw;
    }
    remember();
    revision->previous = nullptr, revision->stats = nullptr;
    Positions position;
    bool reuse = headers && position.match(*headers, *revision);
    if (!reuse || !view.revision || !index.program) {
      auto root = revision->files.find(revision->source.root);
      if (root != revision->files.end()) index.program = entryTokens(root->second->words);
    }
    if (!reuse) {
      position = {};
      auto& p = revision->parser.emplace(revision->source);
      p.bindings = &revision->bindings;
      try {
        p.parseDeclarations(options.exports);
      } catch (const Error&) {
        index.stats.declarations = revision->bindings.declarations.size();
        throw;
      }
      for (auto& [name, s] : p.signatures)
        if (!name.empty())
          revision->functions.emplace(s.start, Revision::Head{show(name), show(p.title(name)), signature(name, p),
                                                              s.stage == "gpu", nativeDeclaration(p, name),
                                                              p.exports.has(name)});
      index.stats.declarations = revision->bindings.declarations.size();
      headers = revision;
    }
    revision->memory.detach();
    View next;
    next.revision = revision;
    next.collect(*headers, position, options.overlay);
    auto dirty = invalidate(next, view, reuse);
    if (!dirty.empty()) {
      // Body nodes live for one update. Imported types are owned by the frozen
      // declaration arena; seed this temporary arena so pointer equality holds.
      Compilation temporary;
      temporary.types = headers->memory.types;
      std::optional<Parser> parser;
      for (auto b : dirty) {
        if (!parser) {
          auto& p = parser.emplace(*headers->parser);
          p.tokens = next.tokens();
          p.bodyUses = {};
          p.uses = newUses();
          if (reuse) {
            for (auto& [_, s] : p.signatures) s.start = position(s.start);
            for (auto& d : next.globals.names)
              if (!among(d.kind, "field", "function")) p.places[p.tokens[d.at].text] = p.line(d.at);
            for (auto body : dirty)
              for (auto& token : body->words(p.tokens)) p.reserved.insert(token.text);
          }
        }
        Bindings bindings;
        parser->bindings = &bindings;
        auto& s = parser->signatures.at(b->internal);
        if (s.result == parser->automatic ||
            std::ranges::any_of(s.params, [&](Node p) { return p->type == parser->automatic; }))
          continue;
        ++index.stats.functions;
        try {
          parser->parseBody(b->internal);
        } catch (const Error& error) {
          index.diagnostics.push_back(error);
          b->error = error;
        }
        for (auto& d : bindings.declarations)
          next.define(b->scope, d, b->start, d.end ? d.end : b->end, b->id);
        for (auto& r : bindings.references)
          next.refer(b->scope, r.at, b->start, r.record, r.target);
        b->scope.operators = std::move(bindings.operators);
        if (b->error) parser.reset();
      }
    }
    view = std::move(next);
  }
};

SemanticIndex::SemanticIndex() : state(std::make_unique<State>()) {}
SemanticIndex::~SemanticIndex() = default;
SemanticIndex::SemanticIndex(SemanticIndex&&) noexcept = default;
SemanticIndex& SemanticIndex::operator=(SemanticIndex&&) noexcept = default;

void SemanticIndex::update(string_view program, Options options, bool editsOnly) {
  stats = {};
  diagnostics.clear();
  try {
    state->update(program, options, *this, editsOnly);
  } catch (const Error& e) {
    diagnostics.push_back(e);
    state->view = {};
  }
}

std::optional<Symbol> SemanticIndex::lookup(string_view path, int line, int column) const {
  auto& view = state->view;
  int at = view.cursor(path, line, column);
  if (at < 0) return {};
  auto& word = view.tokens()[at];
  if (word.line != line || word.column > column) return {};
  auto [d, offset] = view.find(at);
  if (!d) return {};
  if (d->interfaceIndex >= 0) {
    auto result = view.interfaces[d->interfaceIndex];
    result.occurrence = location(word);
    return result;
  }
  return Symbol{d->name, d->detail, d->kind, location(view.tokens()[d->at + offset]), location(word)};
}

std::span<const Symbol> SemanticIndex::interfaces() const { return state->view.interfaces; }

std::vector<Location> SemanticIndex::references(string_view path, int line, int column, bool declaration) const {
  auto& view = state->view;
  std::vector<Location> result;
  auto symbol = lookup(path, line, column);
  if (!symbol) return result;
  auto [d, offset] = view.find(view.cursor(path, line, column));
  if (declaration) result.push_back(symbol->definition);
  auto add = [&](const Scope& scope, int base) {
    for (auto& r : scope.uses)
      if (r.id == d->id) result.push_back(location(view.tokens()[r.at + base]));
  };
  add(view.globals, 0);
  for (auto& b : view.bodies) add(b.scope, b.start);
  return result;
}

std::vector<Symbol> SemanticIndex::completion(string_view path, int line, int column) const {
  auto& view = state->view;
  std::vector<Symbol> result;
  int at = view.cursor(path, line, column);
  auto add = [&](const Definition& d, int offset) {
    auto place = location(view.tokens()[d.at + offset]);
    result.push_back({d.name, d.detail, d.kind, place, place});
  };
  auto b = view.body(at);
  if (at > 0 && view.tokens()[at - 1].text == ".") {
    auto id = b ? b->scope.key(at - b->start) : view.globals.key(at);
    auto owner = id.substr(0, id.find('.'));
    for (auto& d : view.globals.names)
      if (d.kind == "field" && d.id.substr(0, d.id.find('.')) == owner) add(d, 0);
    return result;
  }
  if (b)
    for (auto& d : b->scope.names)
      if (d.at < at - b->start && at - b->start < d.end) add(d, b->start);
  for (auto& d : view.globals.names)
    if (d.kind != "field" && !(b && b->scope.local(d.name, at - b->start))) {
      if (d.kind == "function" && (at < 0 || !view.tokens()[at].file->library) &&
          view.tokens()[d.at].file->library && privateFunction(d.name)) continue;
      add(d, 0);
    }
  return result;
}
}
