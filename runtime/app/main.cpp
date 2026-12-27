// The process of a launcher.
#include <iostream>
#include "launcher.hpp"

#ifdef __MINGW32__
// Otherwise its C library replaces an argument like *.txt with the names of files.
extern "C" {
int _dowildcard = 0;
}
#endif

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) try {
#else
int main(int argc, char** argv) try {
#endif
  std::vector<std::string> arguments;
  for (int i = 1; i < argc; ++i) {
    auto bytes = std::filesystem::path(argv[i]).u8string();
    arguments.emplace_back(bytes.begin(), bytes.end());
  }
  launch(arguments);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
