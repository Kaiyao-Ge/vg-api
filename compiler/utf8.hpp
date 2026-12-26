#pragma once
// Convert text between UTF-8 and code points.
#include <string>
#include <string_view>

namespace vg {
// Decodes to code points, which columns in messages count. The text must be valid UTF-8. The lexer
// checks all sources except lib/prelude.vg.
inline std::u32string decode(std::string_view text) {
  std::u32string result;
  for (unsigned char c : text)
    if (c < 0x80) result += c;
    else if (c >= 0xC0) result += c & (c < 0xE0 ? 0x1F : c < 0xF0 ? 0x0F : 0x07);
    else result.back() = result.back() << 6 | (c & 0x3F);
  return result;
}

inline void append(std::string& text, char32_t c) {
  if (c < 0x80) return void(text += char(c));
  const int more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
  text += char((more == 1 ? 0xC0 : more == 2 ? 0xE0 : 0xF0) | c >> 6 * more);
  for (int i = more; i--;) text += char(0x80 | (c >> 6 * i & 0x3F));
}

inline std::string encode(std::u32string_view text) {
  std::string result;
  for (char32_t c : text) append(result, c);
  return result;
}
}
