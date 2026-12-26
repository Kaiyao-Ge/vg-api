#include "files.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <functional>
#include <ranges>
#include <set>
#include <thread>

#include "ir.hpp"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace vg {
namespace fs = std::filesystem;

std::string utf8(const fs::path& path) {
  auto text = path.generic_u8string();
  return {text.begin(), text.end()};
}

fs::path fromUtf8(std::string_view text) { return std::u8string(text.begin(), text.end()); }

// The absolute path with links resolved. The part that exists gets its name in the file system.
fs::path resolved(const fs::path& path) {
#ifdef _WIN32
  const auto full = fs::absolute(path).lexically_normal();
  fs::path rest;
  for (auto known = full; known.has_relative_path(); rest = known.filename() / rest, known = known.parent_path()) {
    auto file = CreateFileW(known.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (file == INVALID_HANDLE_VALUE) continue;
    std::wstring name(32768, 0);
    name.resize(GetFinalPathNameByHandleW(file, name.data(), DWORD(name.size()), 0));
    CloseHandle(file);
    if (name.starts_with(L"\\\\?\\UNC\\")) name.replace(0, 7, L"\\");
    else if (name.starts_with(L"\\\\?\\")) name.erase(0, 4);
    if (name.empty()) break;
    return rest.empty() ? fs::path(name) : fs::path(name) / rest.parent_path();
  }
  return full;
#else
  return fs::weakly_canonical(fs::absolute(path));
#endif
}

std::string contents(const fs::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file || fs::is_directory(path)) throw Error("Cannot read " + utf8(path));
  return {std::istreambuf_iterator<char>(file), {}};
}

void save(const fs::path& path, std::string_view data) {
  std::ofstream file(path, std::ios::binary);
  file.write(data.data(), std::streamsize(data.size()));
  file.close();
  if (!file) throw Error("Cannot write " + utf8(path));
}

namespace {
// Only one process at a time can write to a folder. The system releases the lock if the process ends.
struct Lock {
#ifdef _WIN32
  HANDLE mutex;
  explicit Lock(const fs::path& folder) {
    auto name = resolved(folder).wstring();
    CharLowerBuffW(name.data(), DWORD(name.size()));
    uint64_t hash = 0xCBF29CE484222325;
    for (wchar_t c : name) hash = (hash ^ c) * 0x100000001B3;
    mutex = CreateMutexW(nullptr, false, (L"Global\\vg-" + std::to_wstring(hash)).c_str());
    if (!mutex || WaitForSingleObject(mutex, INFINITE) == WAIT_FAILED) throw Error("Cannot lock " + utf8(folder));
  }
  ~Lock() { ReleaseMutex(mutex), CloseHandle(mutex); }
#else
  int file;
  explicit Lock(const fs::path& folder) : file(open(folder.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)) {
    if (file < 0 || flock(file, LOCK_EX)) throw Error("Cannot lock " + utf8(folder));
  }
  ~Lock() { close(file); }
#endif
  Lock(const Lock&) = delete;
};

// Retries an action that fails. Windows can keep a program file open for a moment after the program ended, for example
// to scan it. Throws Error if the last attempt fails.
void insist(const fs::path& path, const std::function<void(std::error_code&)>& action) {
  for (int pause : {100, 400, 1000, 0}) {
    std::error_code failure;
    action(failure);
    if (!failure) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(pause));
  }
  throw Error("Cannot replace " + utf8(path) + ". Is it in use or read-only? Another folder can be chosen with --out");
}

void move(const fs::path& path, const fs::path& to) {
  insist(to, [&](auto& failure) { fs::rename(path, to, failure); });
}

void discard(const fs::path& path) {
  insist(path, [&](auto& failure) { fs::remove(path, failure); });
}

// Returns true if something exists at this path, including a link without a target.
bool taken(const fs::path& path) { return fs::exists(fs::symlink_status(path)); }

// Returns true for an empty file, or a folder that contains only empty files and such folders. A build that was stopped
// may leave them, so they can be replaced.
bool vacant(const fs::path& path) {
  const auto kind = fs::symlink_status(path);
  if (!fs::is_directory(kind)) return fs::is_regular_file(kind) && fs::is_empty(path);
  return std::ranges::all_of(fs::directory_iterator(path), [](auto& entry) { return vacant(entry.path()); });
}

// Returns true if this folder cannot be created because the path or one of its parents is not a folder.
bool blocked(const fs::path& folder) {
  return taken(folder) ? !fs::is_directory(folder) : folder.has_relative_path() && blocked(folder.parent_path());
}
}

// The new files and copies of the old ones are first written to a stage folder. Its mark file is written first and
// deleted last, and shows that the folder belongs to VG. The program file is removed before the files that it needs
// change, and the new one is added after them. So a mix of old and new files never starts, even after a killed build.
void publish(const Files& files, const fs::path& out, const std::string& owner) {
  const auto refuse = [&] {
    throw Error(utf8(out) + " holds files that no earlier build of " + owner +
                " wrote. Choose another folder with --out, or empty this one");
  };
  if (blocked(out)) refuse();
  fs::create_directories(out);
  const Lock lock(out);
  const std::string list = "vg-files.txt", stageName = "vg-files.new", &program = files.front().first;
  const auto stage = out / stageName, mark = stage / list, before = stage / "old", after = stage / "new";
  auto at = [](const fs::path& folder, const std::string& name) { return folder / fromUtf8(name); };
  std::set<std::string> old, names;
  std::string first;
  if (std::ifstream lines(out / list); std::getline(lines, first))
    for (std::string line; std::getline(lines, line);) old.insert(line);
  for (auto& [name, data] : files) names.insert(name);
  auto all = old;
  all.insert(names.begin(), names.end());

  const auto marked = owner + "\n" + stageName;
  bool foreign = taken(stage) && !(fs::is_directory(fs::symlink_status(stage)) &&
                                   (vacant(stage) || (fs::is_regular_file(mark) && contents(mark) == marked)));
  foreign |= first != owner && std::ranges::any_of(fs::directory_iterator(out), [&](auto& entry) {
    return entry.path() != stage && !vacant(entry.path());
  });
  for (auto& name : all)
    foreign |= (old.contains(name) ? fs::is_directory(at(out, name)) : taken(at(out, name))) ||
               blocked(at(out, name).parent_path());
  if (foreign) refuse();

  auto clear = [&](std::error_code& failure) {
    failure.clear();
    for (auto& path : {before, after, mark, stage})
      if (!failure) fs::remove_all(path, failure);
  };
  std::vector<std::string> changed;
  auto put = [&](const std::string& name) {
    fs::create_directories(at(out, name).parent_path());
    move(at(after, name), at(out, name));
    changed.push_back(name);
  };
  auto drop = [&](const std::string& name) {
    discard(at(out, name));
    changed.push_back(name);
  };
  // The new list replaces the old one with a rename, so a killed build leaves a complete list.
  auto record = [&](const std::set<std::string>& names) {
    auto text = owner;
    for (auto& name : names) text += "\n" + name;
    save(after / list, text);
    put(list);
  };
  insist(stage, clear);
  // If all files are already up to date, change nothing. An unchanged program can then be built again while it runs.
  if (first == owner && old == names && std::ranges::all_of(files, [&](auto& file) {
        const auto path = at(out, file.first);
        return fs::exists(path) && contents(path) == file.second;
      }))
    return;
  std::error_code ignored;
  try {
    fs::create_directories(stage);
    save(mark, marked);
    // Copy the old files instead of renaming them, because a running program can be renamed but not replaced.
    auto copied = old;
    copied.insert(list);
    for (auto& name : copied)
      if (fs::exists(at(out, name))) {
        fs::create_directories(at(before, name).parent_path());
        fs::copy_file(at(out, name), at(before, name));
        fs::permissions(at(before, name), fs::perms::owner_write, fs::perm_options::add);
      }
    for (auto& [name, data] : files) {
      fs::create_directories(at(after, name).parent_path());
      save(at(after, name), data);
    }
    if (program == owner)  // Not for a module, whose main file is an object file.
      fs::permissions(at(after, program), fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                      fs::perm_options::add);
    record(all);
    drop(program);
    for (auto& name : names)
      if (name != program) put(name);
    for (auto& name : old)
      if (!names.contains(name)) drop(name);
    move(at(after, program), at(out, program));
    record(names);
  } catch (...) {
    // Remove the new program, then undo the changes in reverse order. If this fails too, the list that contains both
    // the old and the new names remains.
    if (changed.size() > 1) discard(at(out, program));
    for (auto& name : changed | std::views::reverse)
      if (fs::exists(at(before, name))) move(at(before, name), at(out, name));
      else discard(at(out, name));
    clear(ignored);
    throw;
  }
  clear(ignored);  // If this fails, the next build removes the stage.
}

#ifdef _WIN32
// Quotes an argument so that the C library of the new program splits the command line correctly.
static std::wstring quoted(const std::wstring& argument) {
  std::wstring result = L"\"";
  size_t slashes = 0;
  for (wchar_t c : argument) {
    if (c == L'"') result.append(slashes + 1, L'\\');
    slashes = c == L'\\' ? slashes + 1 : 0;
    result += c;
  }
  return result.append(slashes, L'\\') + L'"';
}

int64_t start(const std::vector<fs::path>& command) {
  std::wstring line;
  for (auto& argument : command) line += quoted(argument.native()) + L' ';
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  PROCESS_INFORMATION process;
  if (!CreateProcessW(nullptr, line.data(), nullptr, nullptr, true, 0, nullptr, nullptr, &startup, &process))
    throw Error("Cannot start " + utf8(command[0]));
  WaitForSingleObject(process.hProcess, INFINITE);
  DWORD code;
  GetExitCodeProcess(process.hProcess, &code);
  CloseHandle(process.hThread), CloseHandle(process.hProcess);
  return code;
}

fs::path executable() {
  std::wstring path(32768, L'\0');
  return path.substr(0, GetModuleFileNameW(nullptr, path.data(), DWORD(path.size())));
}

fs::path which(const std::string& name) {
  std::wstring path(32768, L'\0');
  path.resize(SearchPathW(nullptr, fs::path(name).c_str(), L".exe", DWORD(path.size()), path.data(), nullptr));
  return path;
}
#else
int64_t start(const std::vector<fs::path>& command) {
  std::vector<char*> arguments;
  for (auto& argument : command) arguments.push_back(const_cast<char*>(argument.c_str()));
  arguments.push_back(nullptr);
  pid_t process;
  int status;
  if (posix_spawnp(&process, arguments[0], nullptr, nullptr, arguments.data(), environ))
    throw Error("Cannot start " + utf8(command[0]));
  waitpid(process, &status, 0);
  return WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
}

fs::path executable() { return fs::read_symlink("/proc/self/exe"); }

fs::path which(const std::string& name) {
  auto path = std::getenv("PATH");
  std::istringstream folders(path ? path : "");
  for (std::string folder; std::getline(folders, folder, ':');)
    if (auto file = fs::path(folder) / name; fs::is_regular_file(file) && !access(file.c_str(), X_OK)) return file;
  return {};
}
#endif
}
