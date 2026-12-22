#include "native.hpp"

extern "C" int32_t vg_error(vg_context* ctx, const char* detail) {
  if (ctx && detail) {
    try { ctx->error = detail; } catch (...) {}
  }
  return 1;
}

std::string vg::NativeCall::copyString(const char* value) const {
  if (!value) fail("null string result");
  auto p = reinterpret_cast<const unsigned char*>(value);
  while (*p) {
    unsigned lead = *p++;
    if (lead < 0x80) continue;
    // Exclude overlong encodings, surrogates and values above U+10FFFF.
    if (lead < 0xc2 || lead > 0xf4 || (lead == 0xe0 && *p < 0xa0) ||
        (lead == 0xed && *p >= 0xa0) || (lead == 0xf0 && *p < 0x90) ||
        (lead == 0xf4 && *p >= 0x90))
      fail("invalid UTF-8 string result");
    for (int i = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3; i > 0; --i)
      if ((*p++ & 0xc0) != 0x80) fail("invalid UTF-8 string result");
  }
  return value;
}
