// Both modules have the same functions, and both callbacks have the same type.
#include "vg_module.hpp"
#include <functional>
int SIDE(const char* device) {
    int result = 0;
    std::function<void(vg::Module&)> body = [&](vg::Module& m) { result = m.step(1); };
    vg::run({.device=device}, body);
    return result;
}
