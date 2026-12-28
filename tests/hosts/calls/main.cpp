#include "vg_module.hpp"
extern "C" int32_t vg_ext_twice(vg_context* ctx, int32_t x, int32_t* a, int32_t n, int32_t* result) {
    a[0] = 2*x;
    *result = n;
    return x < 0 ? vg_error(ctx, "too small") : 0;
}
extern "C" int32_t vg_ext_lose(vg_context* ctx, int32_t* a, int32_t n, int32_t bad) {
    for (int i = 0; i < n; ++i) a[i] = i + 1;
    return bad ? vg_error(ctx, "lost") : 0;
}
extern "C" int32_t vg_ext_fail(vg_context*, int32_t code) { return code; }
int left(const char* device), right(const char* device);
void attempt(const char* name, auto body) {
    std::cout << name << ": ";
    try { std::cout << body() << "\n"; }
    catch (const std::exception& e) { std::cout << e.what() << "\n"; }
}
int main(int, char** argv) try {
    std::cout << "left " << left(argv[1]) << " right " << right(argv[1]) << "\n";
    vg::Input keys;
    keys.down[65] = true;
    keys.width = 640;
    auto exercise = [&](int session, vg::Module& m) {
        std::cout << "session " << session << " " << m.input(65) << "\n";
        auto a = m.array(std::vector<int>{1,2,3,4});
        std::vector<int> b{1,2,3,4};
        auto gather = [&](int k) { m.gather(b, k); return b[0]; };
        auto kept = [&] { std::cout << "kept: " << b[0] << " " << m.values(a)[3] << "\n"; };
        for (int i : {4, 4, 3}) attempt("pick", [&] { return m.pick(a, i); });
        for (int n : {5, 5, 4}) attempt("total", [&] { return m.total(a, n); });
        for (int k : {9, 9}) attempt("gather", [&] { return gather(k); });
        kept();
        attempt("gather", [&] { return gather(1); });
        for (int x : {-1, -1}) attempt("native", [&] { return m.native(b, x); });
        kept();
        attempt("native", [&] { return m.native(b, 7); });
        kept();
        for (int n : {-3, 41}) attempt("words", [&] { return m.words(n); });
        attempt("big", [&] { return m.big(4); });
        auto c = m.array(std::vector<int>{17,18,19});
        m.share(c);
        for (int bad : {1, 0}) {
            attempt("lose", [&] { m.tryIt(c, bad); return "done"; });
            std::cout << "shared: " << m.values(c)[0] << " " << m.values(c)[2] << " " << m.first() << "\n";
        }
        attempt("zip", [&] { m.zip(std::vector<int>{4,4,4}, std::vector<int>{4,4}, c); return "done"; });
        m.share(c);
        attempt("zip", [&] { m.zip(std::vector<int>{4,4,4}, std::vector<int>{4,4}, c); return "done"; });
        std::cout << "kept: " << m.values(c)[0] << " " << m.values(c)[2] << "\n";
        auto none = m.array(std::vector<int>{1,2});
        attempt("shrink", [&] { m.shrink(none); return "done"; });
        for (int k = 0; k < 7; ++k) {
            m.share(none);
            attempt("empty", [&] {
                k == 0 ? m.addAll(none) : k == 1 ? m.addEach(none) : k == 2 ? m.scatter(none) :
                k == 3 ? m.tryIt(none, 0) : k == 4 ? m.shrink(none) : k == 5 ? m.twofold(none) : m.flip(none);
                return m.values(none).size();
            });
        }
        attempt("stop", [&] { m.stop(3); return "done"; });
    };
    vg::run({.device=argv[1], .input=&keys}, [&](vg::Module& a) {
        auto resident = a.array(std::vector<int>{17,18});
        vg::run({.device=argv[1]}, [&](vg::Module& b) {
            std::cout << "A B A " << a.count(1) << " " << b.count(1) << " " << a.count(1) << "\n";
            attempt("foreign", [&] { return b.pick(resident, 0); });
            exercise(1, a);
            exercise(2, b);
            std::cout << "B A " << b.count(1) << " " << a.count(1) << " " << a.pick(resident, 1) << "\n";
        });
        std::cout << "A " << a.count(1) << "\n";
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
