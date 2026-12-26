"""A scalar binds at its definition. Consumers decide where it is observed."""
import subprocess
import unittest

from compiler.collectives import GROUP_SIZE
from .differential import launched, observe, variants
from .gpu import GpuTest
from .programs import parse
from .reference import evaluate
from .test_app import APPLICATIONS


CAPTURE = """
Array<int> input(8);
Array<int> out(1);
int total = 0;
gpu int twice(int x) {return x*2;}
gpu void measure() { total = sum(input); }
gpu void save(int old) {
    total = sum(map(input,twice));
    parallel for (int i : range(1)) {out[i] = old;}
}
gpu void wrap() {save(total);}
cpu void main() {
    input[0] = 42; measure();
    CALL
    print(out[0]); print(total);
}
"""

ORDER = """
Array<int> a(1);
Array<int> out(1);
int total = 0;
gpu void run(){ total = sum(a); }
cpu int change() { a[0]=7; run(); return total; }
gpu void show(int x,int y) {
    parallel for (int i : range(1)) { out[i] = x*100+y; }
}
cpu void main() {
    a[0]=3; run();
    CALL
    print(out[0]);
}
"""

WORK = """
Array<int> data(8);
Array<int> chosen;
Array<int> one(1);
Array<int> dst(8);
int count = 0;
gpu bool keep(int v) { return v > 0; }
gpu void prepare() {
    chosen = filter(data,keep);
    count = sum(data);
    parallel for (int i : range(1)) {one[i]=count;}
}
gpu void mark(int n) {
    parallel for (int i : range(n)) { dst[i]=n; }
}
cpu void main(){
    data[0]=1; data[1]=1; data[2]=1;
    prepare(); mark(VALUE);
    print(dst[2]); print(dst[3]);
}
"""

ITEM = """
Array<float> state(3);
Array<float> dst(2);
gpu void advance() {
    parallel for (int j : range(3)) { state[j] += 2.5; }
}
gpu void display(float a, float b) {
    parallel for (int j : range(1)) { dst[0]=a; dst[1]=b; }
}
cpu float readSlot(Array<float> data, int at) { return data[at]; }
cpu void main() {
    advance();
    int k=1;
    float prev=readSlot(state,k);
    ++k;
    advance();
    display(prev,state[k]);
    print(dst[0]); print(dst[1]);
}
"""

COMPOSE = """
Array<int> data(8);
Array<int> chosen(8);
int total = 0;
gpu bool keep(int x) { return x > 1; }
gpu Array<int> pick(Array<int> src) { return filter(src, keep); }
gpu int measure(Array<int> src) { return sum(src); }
gpu void run() { chosen = pick(data); total = measure(chosen); }
cpu void main() {
    data[0]=1; data[1]=3; data[7]=4; run();
    print(chosen.length()); print(total);
}
"""

REGION = """
Array<int> data(4);
Array<int> items;
Array<int> dst(2);
gpu bool keep(int x) { return x > 0; }
gpu void replaceItems(int first, int n) {
    items = filter(data, keep);
    parallel for (int j : range(1)) { dst[0] = first; dst[1] = n; }
}
gpu void run() {
    items = filter(data, keep);
    parallel for (int i : range(4)) { data[i]=0; }
    replaceItems(items[0], items.length());
}
cpu void main() {
    data[0]=17; run();
    print(dst[0]); print(dst[1]); print(items.length());
}
"""

# Each operand is evaluated once, from left to right. Every program also runs in the source interpreter.
STATE = """
struct S { Array<int> d; Array<int,2> m; int k; };
int n = 1;
Array<int> g = {1,2,3};
cpu int bump() { n += 1; g[0] += 10; return n; }
cpu int two(int a, int b) { return a*100+b; }
cpu int three(int a, int b, int c) { return a*10000+b*100+c; }
cpu int touch(S& s) { s.d[0] += 1; s.m[1,2] += 2; s.k += 3; return s.k; }
cpu int put(Array<int>& a, int i, int v) { a[i] = v; return i; }
cpu int put2(Array<int,2>& a, int v) { a[0,1] = v; return 1; }
cpu int renew(Array<int>& a, int i) { a = {4,5,6,7,8}; return i; }
cpu int first(Array<int> v, int k) { return v[0]+k; }
cpu Array<int> same(Array<int> v) { return v; }
cpu int take(S s, int k) { return s.d[0]*10+s.k+k; }
"""
TRIAL = "cpu void trial() { Array<int> d = {1,2,3}; Array<int,2> m(2,3); S s = S{d,m,1}; BODY }"
EVALUATION = [
    "print(bump()*n); print(n-bump()); print(bump()-n); print(max(bump(),g[0])); print(max(g[0],bump()));",
    "print(two(bump(),n)); print(three(bump(),g[0],n)); print(three(n,bump(),g[0])); print(three(bump(),bump(),n));",
    "print(two(touch(&s),s.k)); print(two(s.k,touch(&s))); print(touch(&s)+s.m[1,2]*s.k); print(take(s,bump()));"
     "S t = S{d,m,touch(&s)}; print(take(S{d,m,bump()},n)); print(t.k);",
    "print(d[put(&d,1,7)]); print(s.d[put(&s.d,1,8)]); print(s.m[0,put2(&s.m,5)]); print(s.m[put2(&s.m,6)-1,1]);"
     "print(d[put(&d,2,9)]+d[2]); print(d[2]+d[put(&d,2,4)]); print(s.d[renew(&s.d,4)]);",
    "print(two(renew(&s.d,3),s.d.length())); s.d = d; print(two(s.d.length(),renew(&s.d,3)));",
    "s.d[put(&s.d,1,30)] += s.d[1]; print(s.d[1]); s.d[0] += put(&s.d,0,50); print(s.d[0]);"
     "d[put(&d,0,2)] = d[0]+1; print(d[0]); s.m[put2(&s.m,8),2] -= s.m[0,1]; print(s.m[1,2]);",
    "if (bump() == n && n == bump()-1) print(1); while (bump() < n+1 && n < 40) print(n);"
     "for (int i=0; i<9 && bump()+i <= n; ++i) print(i); print(bump() > n ? bump() : two(bump(),n)); print(n);",
    "print(first({d[0]},put(&d,0,7))); print(first({d[0]+1,d[1]},put(&d,0,8))); print(first(same(d),put(&d,0,9)));"
     "print(take(S{d,m,d[0]},put(&d,0,3))); print(first(n>0 ? same(d) : same(g),put(&d,0,4)));",
]
FAULTS = ["print(two(bump(),g[n+1]));"]
KERNEL = """
Array<int> a = {1,2,3}; Array<int> b = {0,1,2}; Array<int,2> c(3,4);
gpu int get(Array<int> r, int i, int k) { return r[i]*k+k; }
gpu int only(Array<int> r, int i, int unused) { return i >= 0 ? r[i] : unused; }
gpu int back(Array<int> r, int i, int k) { return i > 0 ? r[i-1]+k : r[i]; }
gpu int nested(Array<int> r, int i) { return get(r,i,back(r,i,b[i])); }
gpu int at(Array<int,2> r, int y, int x, int k) { return r[y,x]*k+k+x; }
gpu void grid() {
    parallel for (int y, int x : range(3,4)) {
        c[y,x] = y*4+x;
        c[y,x] = at(c,b[2-y],3-x,at(c,b[b[y]],x,c[y,x]));
    }
}
"""
TRIAL_STEP = """
gpu void step() { parallel for (int i : range(3)) { BODY } }
cpu void trial() { step(); for (int i=0; i<3; ++i) print(a[i]); grid(); for (int i=0; i<12; ++i) print(c[i/4,i%4]); }
"""
HELPERS = [
    "a[i] = 7+i; a[i] += get(a,i,b[b[i]]); a[i] += nested(a,b[i]);",
    "a[i] = i; a[i] += i == 0 ? 1 : back(a,b[i],a[i]); a[i] += i < 2 ? only(a,i,a[b[i]+1]) : 5;",
    "a[i] = 2+i; for (int j=0; j<back(a,i,2)%5; ++j) a[i] += get(a,b[i],j)%7;"
     "if (get(a,b[b[i]],2) > 9) a[i] -= nested(a,i)%5;",
]
SUBSCRIPTS = [
    "a[b[(b[(i+1)%3]+1)%3]] = i*10; a[b[(b[(i+1)%3]+1)%3]] += b[(1+b[(2+b[(i+1)%3])%3])%3];",
    "a[i] = 2-i; int k = b[b[a[i]]+0]; a[i] = i; a[i] = b[b[a[i]]+0]*10+k;",
    "a[i] = 0; for (int j=0; j<b[b[b[i]]+0]; ++j) a[i] += b[b[j]+0]+1; while (a[i] < b[b[b[1]]+1]*3) a[i] += 2;",
]
OUTSIDE = [
    "a[i] = b[b[b[b[i]]+1]];",
    "a[i] = b[b[b[b[i]]]+1];",
    "a[b[b[b[i]+1]]] = 1;",
    "a[b[b[b[i]]]+1] = 1;",
]
# An argument counts even if the helper does not use it.
LOST = [
    "a[i] = 7; a[i] += only(a,i,b[b[i]*2]);",
    "a[i] = 7; a[i] += i < 2 ? 1 : only(a,i,b[b[i]*2]);",
]

# The helper ends up inside each loop, which has stored into r before. Both save an equal subscript.
INSIDE = launched("""
Array<int> r = {1,2,3,0}; Array<int,2> c(4,4); Array<int> o(4);
gpu int get(int i) { return r[r[r[(i+1)%4]]]; }
gpu void load() { parallel for (int i : range(4)) { r[i] = (i+1)%4; o[i] = c[r[r[(i+1)%4]],get(1)]; } }
gpu void store() { parallel for (int i : range(4)) { r[i] = (i+1)%4; c[r[r[(i+1)%4]],get(1)] = i+5; } }
cpu void main() {
    for (int i=0; i<16; ++i) c[i/4,i%4] = i;
    load(); store();
    for (int i=0; i<4; ++i) print(o[i]);
    for (int i=0; i<16; ++i) print(c[i/4,i%4]);
}
""")


def trials(common, function, bodies):
    """One program that runs every body. Building is slower than running."""
    text = "".join(function.replace("BODY", body).replace("trial", f"trial{i}").replace("step", f"step{i}")
                   for i, body in enumerate(bodies))
    calls = " ".join(f"trial{i}();" for i in range(len(bodies)))
    return launched(common + text + "cpu void main() { " + calls + " }")


STREAMS = """
Array<int> a = {1,2,3,4}; Array<int> b = {4,5,6,7}; Array<int> s = {5,0,7,9}; Array<int> c(4); Array<int> d = {4,5,6,7};
Array<int,2> m(2,3); Array<int> big(40000);
gpu int at(Array<int> r, int i) { return r[i]; }
gpu int more(int x) { return at(a,0)+at(a,3)+x; }
gpu int both(int x, int y) { return a[0]*100+b[2]*10+x+y; }
gpu int corner(int x) { return m[0,1]*10+x; }
gpu int ends(int x) { return big[1]+big[39999]+x; }
gpu int sized(int x) { return d[1]+d.length()+x; }
gpu int front(int x) { return c[0]+c.length()*10+x; }
gpu bool good(int x) { return x > 0; }
gpu void run() {
    a = map(a,more); b = map(a,b,both); a = map(a,b,both); a = scan(map(a,more));
    m = map(m,corner); big = scan(map(big,ends));
}
gpu void select() { c = filter(s,good); }
gpu void follow() { d = map(c,sized); }
gpu void sums() { d = scan(map(c,sized)); c = map(c,front); }
cpu void show(Array<int> x) { print(x.length()); for (int i=0; i<x.length(); ++i) print(x[i]); }
cpu void main() {
    for (int i=0; i<6; ++i) m[i/3,i%3] = i+1;
    for (int i=0; i<big.length(); ++i) big[i] = i%3;
    Array<int> old = a;
    run(); show(a); show(b); show(old); show(flatten(m)); print(big[0]); print(big[200]); print(big[39999]);
    select(); follow(); show(d); sums(); show(d); show(c);
}
"""
ELEMENTS = """
Array<int,2> m(2,3); Array<int,3> t(2,2,2); Array<int> g = {1,2};
gpu void add(int x, int y, int z) { parallel for (int i : range(2)) g[i] += x*100+y*10+z*i; }
cpu void main() { m[1,2] = 5; t[1,0,1] = 7; add(m[1,2],t[1,0,1],g[1]); print(g[0]); print(g[1]); }
"""


class ValueTest(unittest.TestCase):
    def test_evaluation_on_all_targets(self):
        cases = [(STREAMS, None), (ELEMENTS, None), (INSIDE, None)]
        for common, function, bodies, faults in (
                (STATE, TRIAL, EVALUATION, FAULTS), (KERNEL, TRIAL_STEP, HELPERS, LOST),
                (KERNEL, TRIAL_STEP, SUBSCRIPTS, OUTSIDE)):
            cases.append((trials(common, function, bodies), None))
            cases.extend((trials(common, function, [body]), "E0201") for body in faults)
        for source, error in cases:
            expected = evaluate(source)
            self.assertEqual(expected[1], error)
            for target in APPLICATIONS:
                for options in variants(target, True) if source == STREAMS else [{}]:
                    with self.subTest(source, target=target, options=options):
                        self.assertEqual(observe(source, target, options), expected)

    def test_order_in_definitions(self):
        trace = parse(ORDER.replace("CALL", "show(total,change());")).dump().split("definitions")[1]
        self.assertIn("total#1 ->", trace)
        self.assertLess(trace.index("total#1 ->"), trace.index("-> total#2"))
        self.assertRegex(trace, r"parallel .*x#1.*y#1.* -> out#1")

    def test_conditional_dependencies_join(self):
        code = ORDER.replace("CALL", "show(total, a[0]==3 ? 2 : change()); print(total);")
        trace = parse(code).dump().split("definitions")[1]
        self.assertRegex(trace, r"join total#1 or total#2 -> total#3")
        self.assertIn("print total#3", trace)

    def test_no_collective_from_one_lane(self):
        invalid = COMPOSE.replace("chosen = pick(data); total = measure(chosen);",
                                  "parallel for(int i : range(8)){chosen[i]=measure(data);}")
        with self.assertRaisesRegex(ValueError, "entry|region"):
            parse(invalid)

    def test_typed_argument_is_bound_before_refilter(self):
        trace = parse(REGION).dump().split("definitions")[1]
        self.assertLess(trace.index("items.length#1 ->"), trace.index("items.length#2"))


class ValueGpuTest(GpuTest):
    def test_typed_region_arguments(self):
        self.assertEqual(self.compute(REGION, reads=3), ["17", "1", "0"])

    def test_element_result(self):
        code = COMPOSE.replace("return sum(src);", "return src[0];")
        self.assertEqual(self.compute(code), ["2", "3"])
        host = code.replace("total = measure(chosen);", "").replace(
            "print(total);", "print(measure(chosen));")
        self.assertEqual(self.compute(host, reads=3), ["2", "3"])  # The CPU reads the element itself.

    def test_capture_in_gpu_region(self):
        for call in ("wrap();", "save(total);"):
            for fuse, ref in ((True, False), (False, True)):
                with self.subTest(call=call, fuse=fuse):
                    self.assertEqual(self.compute(CAPTURE.replace("CALL", call), reads=2,
                                                  fuse=fuse, reference=ref), ["42", "84"])

    def test_order_and_single_evaluation(self):
        for call in ("show(total,change());", "int x=total; int y=change(); show(x,y);"):
            with self.subTest(call=call):
                self.assertEqual(self.compute(ORDER.replace("CALL", call), reads=1), ["307"])
        nested = ORDER.replace("CALL", "show(change(),change());").replace("a[0]=7;", "a[0]+=1;")
        self.assertEqual(self.compute(nested), ["405"])

    def test_conditional_keeps_effects_in_the_taken_arm(self):
        code = ORDER.replace("CALL", "show(total, a[0]==3 ? 2 : change()); print(total);")
        self.assertEqual(self.compute(code), ["3", "302"])

    def test_array_values_through_cpu_return(self):
        self.assertEqual(self.compute(ITEM, reads=2), ["2.5", "5"])
        observed = ITEM.replace("display(prev,state[k]);", "print(prev); display(prev,state[k]);")
        self.assertEqual(self.compute(observed, reads=3), ["2.5", "2.5", "5"])

    def test_capture_before_mutation_through_an_alias(self):
        code = ITEM.replace("float prev=readSlot(state,k);", """
            Array<float> alias=state;
            float prev=alias[k];""").replace("++k;", "state[k]=12.0; ++k;")
        self.assertEqual(self.compute(code, reads=2), ["2.5", "5"])

    def test_dynamic_element_keeps_its_original_bounds(self):
        code = WORK.replace("prepare(); mark(VALUE);", """
            prepare();
            int old = chosen[2];
            data[2]=0; prepare();
            mark(old);""").replace("print(dst[2]);", "print(dst[0]);")
        self.assertEqual(self.compute(code, reads=2), ["1", "0"])
        bad = code.replace("chosen[2];", "chosen[3];").replace("data[2]=0;", "data[3]=1;")
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.compute(bad)
        self.assertIn("out of bounds", error.exception.stdout)

    def test_indirect_range_from_all_sources(self):
        for value in ("count", "one[0]", "chosen.length()"):
            with self.subTest(source=value):
                self.assertEqual(self.compute(WORK.replace("VALUE", value), reads=2,
                                              indirect=1), ["3", "0"])

    def test_indirect_subscript_from_a_gpu_value(self):
        code = WORK.replace("mark(VALUE);", "int k = count; mark(data[k]);")
        self.assertEqual(self.compute(code, reads=2, indirect=1), ["0", "0"])

    def test_ranges_in_composed_gpu_entry(self):
        code = WORK[:WORK.index("gpu void mark")] + """
gpu int countOnes(Array<int> xs) { return sum(xs); }
gpu void run() {
    int n = countOnes(data);
    parallel for (int i : range(n)) { dst[i]=n; }
    parallel for (int j : range(one[0])) { dst[j]+=1; }
    parallel for (int k : range(count)) { dst[k]+=1; }
}
cpu void main() {
    data[0]=1; data[1]=1; data[2]=1;
    prepare(); run(); print(dst[2]); print(dst[3]);
}
"""
        self.assertEqual(self.compute(code, reads=2, indirect=3), ["5", "0"])

    def test_boundary_sizes_without_observation(self):
        g = GROUP_SIZE
        capacity = 2 * g + 2
        program = """
Array<int> data(1);
Array<int> dst(SIZE);
int count=0;
gpu void size() { count = sum(data); }
gpu void fill(int n) { parallel for (int i : range(n)) { dst[i]=n; } }
cpu void main() { BODY }
""".replace("SIZE", str(capacity))
        sizes = [capacity, 0, g+1, g, g-1, 1, 0]
        calls = " ".join(f"data[0]={n}; size(); fill(count);" for n in sizes)
        check = " ".join(f"print(dst[{i}]);" for i in [0, 1, g-2, g-1, g, g+1, capacity-1])
        self.assertEqual(self.compute(program.replace("BODY", calls + check), reads=7, indirect=7),
                         list(map(str, [1, g-1, g-1, g, g+1, capacity, capacity])))
        for n in (-1, capacity+1, 2147483647):
            with self.subTest(n=n):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    self.compute(program.replace("BODY", f"data[0]={n}; size(); fill(count);"))
                self.assertIn("out of bounds", error.exception.stdout)

    def test_whole_result_call_in_gpu_region(self):
        for fuse, ref in ((True, False), (False, True)):
            self.assertEqual(self.compute(COMPOSE, fuse=fuse, reference=ref, reads=2), ["2", "7"])
