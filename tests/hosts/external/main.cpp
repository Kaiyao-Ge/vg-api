#include "vg_module.hpp"
#include <iostream>
int main(int argc, char** argv) try {
    vg::run({.device=argv[1], .storage=argv[2], .report=true}, [&](auto& app) {
        std::vector<int> a{5,6};
        if (argc>3) {
            try { app.scatter(a,3); }
            catch (...) { std::cout << "retained=" << a[0] << "\n"; throw; }
            std::cout << "escaped\n"; return;
        }
        app.bump(a);
        std::cout << a[0] << " " << a[1] << "\n";
        for (int n : {3, 20000, 2}) {
            const std::vector<float> v(n,1.5f);
            std::vector<float> out(n+1,11);
            app.scale(v, out, 2.f);
            std::cout << out[n-1] << " " << out[n] << " " << app.nextValue(2) << "\n";
            app.scale(out, out, 3.f);
            std::cout << out[0] << " " << out[n] << "\n";
        }
        auto state=app.array(a);
        app.bump(state);
        app.bump(state);
        std::cout << app.values(state)[0] << "\n";
        std::vector<float> x(4);
        try { app.scale(std::span(x).first(3),std::span(x).last(3),1.f); }
        catch(const std::exception&) { std::cout << "overlap\n"; }
        try { app.scale(x, std::span(x).first(0),1.f); }
        catch(const std::exception&) { std::cout << "empty\n"; }
        std::cout << "sum=" << app.total(state) << "\ncorner=" << app.corner(2) << "\npieces=" << app.pieces();
        std::cout << "\nbasics=" << app.basics(2) << "\n";
        std::cout << "order=" << app.order() << "\n";
        // This launch fails after its first array is bound.
        try { app.sky(5); } catch(const std::exception& e) { std::cout << e.what() << "\n"; }
        std::cout << "sky=" << app.sky(6) << "\n";
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
