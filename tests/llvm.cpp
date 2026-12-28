// Run under LeakSanitizer. Each compilation must release its LLVM objects, even on errors.
#include "../compiler/llvm.hpp"

#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  const std::string target = "target triple = \"x86_64-unknown-linux-gnu\"\n";
  const auto valid = target + "define i32 @answer() { ret i32 42 }\n";
  const auto object = vg::objectFile(valid, argv[1]);
  if (object.empty()) return 1;
  for (const auto& invalid : {target + "invalid IR\n",
                              target + "define i32 @bad() { %x = add i32 %x, 1 ret i32 %x }\n",
                              std::string("target triple = \"invalid-unknown-linux-gnu\"\n")}) {
    try {
      vg::objectFile(invalid, argv[1]);
      std::cerr << "LLVM accepted invalid input\n" << invalid;
      return 1;
    } catch (const std::runtime_error& error) {
      const std::string_view message = error.what();
      if (!message.starts_with("LLVM: ") || message == "LLVM: " || message == "LLVM: failed") return 1;
    }
    for (int i = 0; i < 10; ++i)
      if (vg::objectFile(valid, argv[1]) != object) return 1;
  }
}
