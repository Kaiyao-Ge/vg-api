// The process of vg.
#include <filesystem>

#include "vg.hpp"

#ifdef __MINGW32__
extern "C" {
int _dowildcard = 0;  // "*.txt" stays an argument, as on Linux.
}
#endif

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
  std::vector<std::string> words;
  for (int i = 1; i < argc; ++i) {
    auto word = std::filesystem::path(argv[i]).u8string();
    words.emplace_back(word.begin(), word.end());
  }
  return vg::command(words);
}
