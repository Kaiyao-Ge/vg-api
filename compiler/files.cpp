#include "files.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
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

// The absolute path without links. What exists gets its real name.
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
// Writers of one shared folder take turns, also between processes. The system frees the lock if its process ends.
// The lock file is not in the folder, which may belong to the user.
struct Lock {
#ifdef _WIN32
  HANDLE file;
  explicit Lock(const fs::path& folder) {
    auto name = folder.wstring();
    CharLowerBuffW(name.data(), DWORD(name.size()));
    file = CreateFileW(place(utf8(name)).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                       OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    OVERLAPPED start{};
    if (file == INVALID_HANDLE_VALUE || !LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &start))
      throw Error("Cannot lock " + utf8(folder));
  }
  ~Lock() { CloseHandle(file); }
#else
  int file;
  explicit Lock(const fs::path& folder) : file(open(place(folder).c_str(), O_CREAT | O_RDONLY | O_CLOEXEC, 0666)) {
    if (file < 0 || flock(file, LOCK_EX)) throw Error("Cannot lock " + utf8(folder));
  }
  ~Lock() { close(file); }
#endif
  Lock(const Lock&) = delete;

  static fs::path place(const std::string& folder) {
    uint64_t hash = 0xCBF29CE484222325;
    for (unsigned char c : folder) hash = (hash ^ c) * 0x100000001B3;
    return fs::temp_directory_path() / ("vg-" + std::to_string(hash) + ".lock");
  }
};

// Windows keeps a program for a moment after it ended, for example to scan it.
void move(const fs::path& path, const fs::path& to) {
  std::error_code failure;
  for (int pause : {100, 400, 1000}) {
    fs::rename(path, to, failure);
    if (!failure) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(pause));
  }
  fs::rename(path, to);
}
}

void publish(const Files& files, const fs::path& out, const std::string& owner) {
  const auto manifest = out / "vg-files.txt", stage = out / "vg-files.new";
  const Lock lock(resolved(manifest));
  auto at = [](const fs::path& folder, const std::string& name) { return folder / fromUtf8(name); };
  std::set<std::string> old, names;
  std::string first;
  if (std::ifstream list(manifest); std::getline(list, first))
    for (std::string line; std::getline(list, line);) old.insert(line);
  for (auto& [name, data] : files) names.insert(name);

  auto all = old;
  all.insert(names.begin(), names.end());
  bool foreign = first != owner && fs::is_directory(out) &&
                 std::ranges::any_of(fs::directory_iterator(out), [&](auto& entry) { return entry.path() != stage; });
  for (auto& name : all) {
    foreign |= old.contains(name) ? fs::is_directory(at(out, name)) : fs::exists(at(out, name));
    for (auto folder = at(out, name).parent_path(); folder != folder.parent_path(); folder = folder.parent_path())
      foreign |= fs::exists(folder) && !fs::is_directory(folder);
  }
  if (foreign)
    throw Error(utf8(out) + " holds files that no earlier build of " + owner +
                " wrote. Choose another folder with --out");

  // One list replaces the other at once, so a killed build leaves a whole one, and its stage to the next build.
  auto record = [&](const std::set<std::string>& names) {
    auto text = owner;
    for (auto& name : names) text += "\n" + name;
    save(stage / "vg-files.txt", text);
    move(stage / "vg-files.txt", manifest);
  };
  fs::remove_all(stage);
  fs::create_directories(stage);
  auto done = old;  // After a failure the list still names the old files.
  auto finish = [&] {
    std::error_code ignored;
    record(done);
    fs::remove_all(stage, ignored);
  };
  record(all);
  try {
    for (auto& [name, data] : files) {
      fs::create_directories(at(stage, name).parent_path());
      save(at(stage, name), data);
    }
    fs::permissions(at(stage, files.front().first),
                    fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                    fs::perm_options::add);
    // The program comes before its resources: it cannot be replaced while it runs, and then nothing has changed.
    for (auto& [name, data] : files) {
      fs::create_directories(at(out, name).parent_path());
      move(at(stage, name), at(out, name));
      done.insert(name);
    }
    for (auto& name : old)
      if (!names.contains(name)) fs::remove(at(out, name));
    done = names;
  } catch (...) {
    finish();
    throw;
  }
  finish();
}

#ifdef _WIN32
// As the C library of the new program splits its command line.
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
