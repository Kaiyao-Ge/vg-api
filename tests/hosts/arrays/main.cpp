#include "vg_module.hpp"
#include <iostream>
using Ints = std::vector<int>;
std::string show(const Ints& a) {
    std::string s;
    for (size_t i = 0; i < std::min(a.size(), size_t(5)); ++i) s += std::to_string(a[i]) + " ";
    return s;
}
void expect(const char* name, const Ints& got, const Ints& want) {
    std::cout << name << ": " << (got == want ? show(want) : show(got) + "(wrong)") << ": " << show(want) << "\n";
}
void refuse(const char* name, auto body) {
    std::string got = "accepted";
    try { body(); } catch (const std::exception& e) { got = e.what(); }
    const bool refused = got.find("VG E0202  host output length changed") != got.npos;
    std::cout << name << ": " << (refused ? "E0202" : got) << ": E0202\n";
}
int main(int, char** argv) try {
    vg::run({.device=argv[1], .storage=argv[2]}, [](vg::Module& m) {
        for (int n : {2, 20000}) {
            const Ints a(n, 1);
            Ints b(n, 8);
            m.copy(a, b);
            expect("copy between spans", b, a);
            auto r = m.array(a), s = m.array(Ints(n, 8)), t = s;
            m.copy(r, s);
            m.put(r, 9);
            expect("copy between persistent arrays", m.values(s), a);
            expect("copied handle", m.values(t), a);
            expect("temporaries as long as a span", {m.heavy(Ints(n, 3), n)}, {3*n});
        }
        auto r = m.array(Ints{1,2});
        m.keep(r);
        m.put(r, 9);
        expect("saved from a persistent array", {m.first()}, {1});
        expect("persistent array after the save", m.values(r), {9,2});
        Ints a{3,4};
        m.keepPut(a, 9);
        expect("saved from a span", {m.first()}, {3});
        expect("span after the save", a, {9,4});

        Ints next{5,6};
        m.exchange(a);
        m.exchange(next);
        expect("swapped with stored values", {a[0], a[1], next[0], next[1], m.first()}, {3,4,9,4,5});
        auto held = m.array(Ints{7,8});
        m.exchange(held);
        m.put(held, 1);
        expect("persistent array swapped with stored values", {m.values(held)[0], m.values(held)[1], m.first()}, {1,6,7});

        Ints b{1,2,3}, c{1,2,3};
        auto p = m.array(b), q = m.array(b);
        m.mirror(b, b);
        m.turn(c, c);
        m.mirror(p, p);
        m.turn(q, q);
        expect("same span, CPU", b, {3,2,1});
        expect("same span, GPU", c, {3,2,1});
        expect("same persistent array, CPU", m.values(p), {3,2,1});
        expect("same persistent array, GPU", m.values(q), {3,2,1});

        const Ints all{5,6}, some{1,5};
        Ints x{7,8}, y{7,8};
        auto z = m.array(x);
        m.pick(all, x);
        m.pick(all, z);
        expect("filter result that fits", x, all);
        expect("filter result that fits a persistent array", m.values(z), all);
        Ints three(3);
        auto same = m.array(three);
        m.select(three);
        m.select(same);
        expect("filter result of a larger array", three, {5,6,7});
        expect("filter result of a larger array in a persistent one", m.values(same), {5,6,7});
        // Its length is fixed again, and no longer the one of the filter.
        expect("sum of that array", {m.total(same)}, {18});
        m.turn(three, same);
        expect("length of that array in a shader", three, {7,6,5});
        m.turn(same, same);
        expect("that array as both arguments", m.values(same), {7,6,5});
        m.keep(same);
        m.put(same, 9);
        expect("that array after a save", {m.first(), m.total(same)}, {7,20});
        m.exchange(same);
        expect("that array swapped with a stored value", {m.total(same), m.first()}, {18,9});
        x = y;
        refuse("short filter result", [&] { m.pick(some, x); });
        refuse("second of two results", [&] { m.both(some, x, y); });
        expect("spans after an error", {x[0], x[1], y[0], y[1]}, {7,8,7,8});
        refuse("short filter result in a persistent array", [&] { m.pick(some, z); });
        expect("sum after an error", {m.total(z)}, {5});
        Ints input{1}, output{0};
        m.lookup(input, 0, output);
        input[0] = 2;  // Same address, new host value.
        m.lookup(input, 0, output);
        expect("mutated span", output, {2});
        auto data = m.array(input);
        m.lookup(data, 0, output);
        m.lookup(data, 0, output);
        m.put(data, 3);
        m.lookup(data, 0, output);
        expect("modified resident input", output, {3});
        try {
            m.lookup(data, 1, output);
            throw std::runtime_error("missing bounds error");
        } catch (const std::exception& e) {
            if (std::string(e.what()).find("E0201") == std::string::npos) throw;
        }
        expect("failed call kept the span", output, {3});
        output[0] = 0;
        m.lookup(data, 0, output);
        expect("same session after recovery", output, {3});
        // The GPU can reject mismatched lengths before it has a chance to
        // overwrite the destination. Its pending host writes must still exist.
        auto dst = m.array(Ints{5,6});
        m.put(dst, 42);
        try {
            m.addTo(Ints{1,2}, Ints{3}, dst);
            throw std::runtime_error("missing length error");
        } catch (const std::exception& e) {
            if (std::string(e.what()).find("E0202") == std::string::npos) throw;
        }
        if (m.values(dst) != Ints{42,6}) throw std::runtime_error("failed launch lost pending writes");
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
