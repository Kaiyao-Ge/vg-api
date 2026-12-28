#include "session.hpp"
// The test replaces the module, so it keeps the module in its own folder.
static std::filesystem::path place;
#undef VG_FILE
#define VG_FILE place
#include "vg_module.hpp"
#include "vg_native.h"
extern "C" int32_t vg_ext_scale(vg_context* ctx, int32_t* x, int32_t n, float k, float* result) {
    for (int i=0; i<n; ++i) x[i] = int(x[i]*k);
    if (k < 0) return vg_error(ctx, "bad scale");
    *result = float(x[n-1]);
    return 0;
}
int main(int, char** argv) try {
    place = std::filesystem::path(argv[1]) / "vg_module.hpp";
    vg::run({.device=argv[2]}, [](auto& m) {
        auto a = m.array(std::vector<int>{3,4});
        std::cout << m.change(a, 2.5f) << '\n';
        try { m.change(a, -1); }
        catch (const std::exception& e) { std::cout << e.what() << '\n'; }
        std::cout << "retained=" << m.values(a)[0] << '\n';
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
