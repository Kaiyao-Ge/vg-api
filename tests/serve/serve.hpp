#pragma once
// Runs many commands in one process. tests/tools.py sends for each command the number of its texts, then every text
// after its length: the working folder, the standard input and the arguments. A zero byte and the exit code end the
// output of a command.
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

inline int serve(auto command) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
#endif
  const auto home = std::filesystem::current_path();
  auto number = [] {
    size_t n = 0;
    std::cin >> n;
    std::cin.get();
    return n;
  };
  while (const auto count = number()) {
    std::vector<std::string> texts(count);
    for (auto& text : texts) {
      text.resize(number());
      std::cin.read(text.data(), std::streamsize(text.size()));
    }
    std::istringstream input(texts[1]);
    const auto jobs = std::cin.rdbuf(input.rdbuf());
    std::filesystem::current_path(std::u8string(texts[0].begin(), texts[0].end()));
    const int code = command({texts.begin() + 2, texts.end()});
    std::filesystem::current_path(home);  // Windows cannot delete the working folder of a process.
    std::cin.rdbuf(jobs);
    std::cout << '\0' << code << std::endl;
  }
  return 0;
}
