"""Stage 17. Each case also runs in the independent source interpreter."""
import unittest
from pathlib import Path
import re
import tempfile

from .differential import observe
from .reference import evaluate

SHIFT = """
gpu void shift(Array<int>& a) {
    parallel for (int i : range(a.length())) {
        if (i>0) a[i]=a[i-1]+1;
        if (i>0) a[i]+=10;
    }
}
cpu void main() {
    Array<int> a(4); a[0]=3; a[1]=6;
    Array<int> b=a;
    shift(&a);
    print(a[0]); print(a[1]); print(a[2]); print(b[1]);
    Array<int> c(1); c=a; a[0]=5; print(c.length()); print(c[0]);
}
"""
CALL = """
cpu int add(Array<int>& t,int x,int y) { t[0]+=x+y; return t[0]; }
cpu void copy(Array<int> src, Array<int>& dst) { dst[0]=9; print(src[0]); }
cpu void main() {
    Array<int> t(1);
    add(&t,1,add(&t,2,3)); copy(t,&t); print(t[0]);
}
"""
RECORD = """
struct State { Array<int> v; Array<int> p; int count; };
cpu void step(Array<int>& v,Array<int>& p) { v[0]=2; p[0]=3; }
cpu void advance(State& s) { step(&s.v,&s.p); ++s.count; }
cpu void main() {
    Array<int> a(1); State s=State{a,a,0};
    advance(&s); print(s.v[0]); print(s.p[0]); print(a[0]); print(s.count);
    s=State{s.p,s.v,s.count}; print(s.v[0]); print(s.p[0]);
}
"""
SCATTER = """
gpu void scatter(Array<int> keys,Array<int>& b) {
    parallel for (int i:range(keys.length())) { b[keys[i]]+=1; }
}
cpu void main() {
    Array<int> a(3); Array<int> keys(3);
    keys[0]=2; keys[1]=1;
    scatter(keys,&a); print(a[0]); print(a[1]); print(a[2]);
}
"""
GLOBAL = """
Array<int> a(1);
cpu int read() { return a[0]; }
cpu void write(Array<int>& x) { x[0]=read(); }
cpu void main() { write(&a); }
"""
LENGTH = """
Array<int> items(3);
Array<int> kept;
gpu bool positive(int x) { return x>0; }
gpu void choose() { kept=filter(items,positive); }
cpu void bind(Array<int>& slot, Array<int> value) { slot=value; }
gpu void increment(Array<int>& a) {
    parallel for (int i:range(a.length())) a[i]+=1;
}
cpu void main() {
    items[0]=5; items[2]=8; choose();
    Array<int> saved(1); bind(&saved,kept);
    items[0]=0; choose();
    increment(&saved);
    print(saved.length()); print(saved[1]); print(kept.length()); print(kept[0]);
}
"""
HELPER = """
Array<int> taps(3);
gpu int prev(int i) { return i>0 ? taps[i-1] : 0; }
gpu void update() {
    parallel for (int i:range(taps.length())) taps[i]=prev(i);
    parallel for (int i:range(taps.length())) {
        taps[i]+=1;
        taps[i]=prev(i+1);
    }
}
cpu void main() { taps[0]=17; taps[1]=29; update(); print(taps[1]); print(taps[2]); }
"""
REBINDS = """
Array<int> field(1);
gpu void last() { parallel for (int i:range(1)) field[2]+=1; }
cpu void main() {
    Array<int> x(3); x[2]=7;
    field=x; last(); print(field[2]); print(x[2]);
}
"""
REGION = """
Array<int> samples(3);
Array<int> trimmed;
gpu bool keep(int x) { return x>0; }
gpu void trim() { trimmed=filter(samples,keep); }
gpu void twice(Array<int> src, Array<int>& dst) {
    parallel for (int i:range(dst.length())) dst[i]=7;
    parallel for (int i:range(src.length())) dst[i]=src[i]+1;
}
gpu void wrap(Array<int>& arg) { twice(arg,&arg); }
cpu void main() {
    Array<int> w(2); w[0]=3; wrap(&w); print(w[0]); print(w[1]);
    samples[1]=9; trim(); wrap(&trimmed); print(trimmed.length()); print(trimmed[0]);
}
"""
FIELDS = """
struct Pair { int x; int y; };
gpu void move(Array<Pair>& rows) {
    parallel for (int i:range(rows.length())) {
        if (i>0) rows[i].x=rows[i-1].x;
        rows[i].y+=rows[i].x;
    }
}
cpu void main() {
    Array<Pair> rows(3); rows[0].x=2; rows[1].x=3; rows[1].y=5;
    move(&rows); print(rows[0].y); print(rows[1].y); print(rows[2].x);
}
"""
VALID = [(SHIFT,[3,14,17,6,4,3]), (CALL,[11,9]), (RECORD,[2,3,0,1,3,2]), (SCATTER,[1,1,1]),
         (LENGTH,[2,9,1,8]), (HELPER,[18,30]), (REBINDS,[8,7]), (REGION,[4,1,1,10]), (FIELDS,[2,7,3])]
INVALID = [
    GLOBAL,
    CALL.replace("copy(t,&t)", "copy(t,t)"),
    CALL.replace("Array<int>& t", "Array<int> t").replace("add(&t", "add(t"),
    CALL.replace("copy(t,&t)", "copy(t,&t[0])"),
    CALL.replace("Array<int>& dst", "int x").replace("dst[0]=9;", "").replace("copy(t,&t)", "copy(t,add(&t,1,1))"),
    RECORD.replace("step(&s.v,&s.p)", "step(&s.v,&s.v)"),
    RECORD.replace("advance(State& s)", "advance(State& s,Array<int>& b)").replace("advance(&s)", "advance(&s,&s.v)"),
    RECORD.replace("State& s", "State s").replace("advance(&s)", "advance(s)"),
]
ADD = "gpu int add(int x) { return x+a[0]; }"
RUN = ADD + "gpu void run(Array<int>& a) { a=map(b,add); }"
APPLY = ADD + """gpu int safe(int x) { return x+c[0]; }
gpu void apply(auto fn, auto& dst) { dst=map(b,fn); }
gpu void run(Array<int>& a) { apply(FN,&a); }
gpu void other(Array<int>& z) { apply(add,&z); }"""
CHANGE = "cpu int change(Array<int>& t) { t[0]+=1; return 1; } cpu void run(Array<int> x, int y) { print(x[0]); }"
# Functions over the global arrays a, b and c, and a call of them that conflicts with a borrow.
CONFLICTS = {
    "map": (RUN, "run(&a);"),
    "filter": ("gpu bool good(int x) { return x>a.length(); } gpu void run(Array<int>& a) { a=filter(b,good); }", "run(&a);"),
    "other parameter name": (ADD + "gpu void run(Array<int>& z) { z=map(b,add); }", "run(&a);"),
    "loop": (ADD + "gpu void run(Array<int>& a) { parallel for (int i:range(2)) a[i]=add(b[i]); }", "run(&a);"),
    "indirect": (ADD + "gpu int plus(int x) { return add(x); } gpu void run(Array<int>& a) { a=map(b,plus); }", "run(&a);"),
    "generic": (RUN.replace("int add(int", "auto add(auto"), "run(&a);"),
    "nested generic": (ADD + "gpu auto plus(auto x) { return add(x); } gpu void run(Array<int>& a) { a=map(b,plus); }",
                       "run(&a);"),
    "passed on": (RUN + "cpu void again(Array<int>& z) { run(&z); }", "again(&a);"),
    "passed on by the same name": (RUN + "cpu void again(Array<int>& a) { run(&a); }", "again(&a);"),
    "region": (RUN + "gpu void again() { run(&a); }", "again();"),
    "length": ("cpu void run(Array<int>& z) { z[0]=a.length(); }", "run(&a);"),
    "helper on the CPU": (ADD + "cpu void run(Array<int>& z) { z[0]=add(1); }", "run(&a);"),
    "returned array": (ADD + "gpu Array<int> calc(Array<int> x) { return map(x,add); }"
                       "gpu void run(Array<int>& a) { a=calc(b); }", "run(&a);"),
    "unused argument": ("gpu auto first(auto x, auto y) { return x; } gpu void run(Array<int>& z) { z=first(b,a); }",
                        "run(&a);"),
    "callback": (APPLY.replace("FN", "add"), "run(&a);"),
    "later argument": (CHANGE, "run(a,change(&a));"),
    "either arm": (CHANGE, "run(a[0]>0 ? a : b,change(&b));"),
    "later global": ("cpu int touch() { a[0]=0; return 1; } cpu int change() { return touch(); }"
                     "cpu void run(Array<int> x, int y) { print(x[0]); }", "run(a,change());"),
}
SEPARATE = {
    "other global": (RUN.replace("a[0]", "c[0]"), "run(&a);", [12]),
    "hidden global": ("gpu int add(int a) { return a+c[0]; } gpu void run(Array<int>& a) { a=map(b,add); }", "run(&a);", [12]),
    "passed on": (RUN + "cpu void again(Array<int>& a) { run(&a); }", "again(&c);", [0]),
    "callback": (APPLY.replace("FN", "safe"), "run(&a); other(&c);", [12]),
    "expanded parameter": ("gpu void apply(auto& a) { parallel for (int i:range(2)) a[i]=a[i]+1; } gpu void run() { apply(&a); }",
                           "run();", [1]),
    "older value": ("cpu void run(Array<int> x, Array<int>& y) { y[0]=x[0]; }", "run(a,&a);", [0]),
    "older value last": ("cpu void run(Array<int>& y, Array<int> x) { y[0]=x[0]; }", "run(&a,a);", [0]),
    "nested borrow": (CHANGE.replace("run(Array<int> x", "run(Array<int>& x").replace("print(x[0])", "x[0]=y"),
                      "run(&a,change(&a));", [1]),
    "element": (CHANGE.replace("run(Array<int> x", "run(int x").replace("x[0]", "x"), "run(a[0],change(&a));", [0, 1]),
    "list of elements": (CHANGE, "run({a[0],b[a[1]]},change(&a));", [0, 1]),
    "result of a call": (CHANGE + "cpu Array<int> same(Array<int> x) { return x; }",
                         "run(same(a),change(&a));", [0, 1]),
    "record of a copy": ("struct S { Array<int> d; }; cpu int change(Array<int>& t) { t[0]+=1; return 1; }"
                         "cpu void run(S s, int y) { print(s.d[0]); }", "run(S{a},change(&a));", [0, 1]),
    "later read": ("cpu int change() { return a[0]; } cpu void run(Array<int> x, int y) { print(x[0]); }",
                   "run(a,change());", [0, 0]),
    "later change of another array": (CHANGE, "run(a,change(&b));", [0, 0]),
}


def borrows(functions, call):
    return f"Array<int> a(2); Array<int> b={{12,15}}; Array<int> c(2);\n{functions}\ncpu void main() {{ {call} print(a[0]); }}"


DUPLICATE = SCATTER.replace("keys[1]=1", "keys[1]=2")


class VersionTest(unittest.TestCase):
    def test_execution(self):
        from .test_app import APPLICATIONS, build, run
        from compiler.frontend import LIB
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"values.vg"
            src = f'import "{(LIB/"system.vg").as_posix()}";\n'
            for i,(code,_) in enumerate(VALID):
                src += code.replace("void main()", f"void trial{i}()")
            src = src.replace("keys[1]=1;", "keys[1]=1; if (argumentCount()>0) keys[1]=2;")
            path.write_text(src+"cpu void main() {"+"".join(f"trial{i}();" for i in range(len(VALID)))+"}")
            for target in APPLICATIONS:
                with self.subTest(target=target):
                    exe = build(Path(tmp),path,target)
                    result = run(exe,target)
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertNotRegex(result.stdout+result.stderr, "VUID-|SYNC-HAZARD|Validation Error")
                    numbers = [int(n) for n in result.stdout.splitlines() if re.fullmatch(r"-?\d+", n)]
                    self.assertEqual(numbers,[x for _,out in VALID for x in out])
                    bad = run(exe,target,"duplicate")
                    self.assertNotEqual(bad.returncode,0)
                    self.assertIn("E0203",bad.stderr)
                    self.assertIn("values.vg:",bad.stderr)

    def test_storage_choice(self):
        from compiler.frontend import parse
        for target in ("cpu-ref", "vulkan"):
            with self.subTest(target=target):
                shift, = parse(SHIFT,target=target).plan
                self.assertEqual(list(shift.versions.values()),[("a",False)])
                self.assertFalse(shift.owners)
                direct, = parse(SHIFT.replace("a[i-1]", "a[i]"),target=target).plan
                self.assertFalse(direct.versions or direct.owners)
                pointwise = "gpu int inc(int x) { return x+1; }" + SHIFT.replace("a[i-1]+1", "inc(a[i])")
                self.assertFalse(parse(pointwise, target=target).plan[0].versions)
                reverse = """Array<int> a(4);
gpu void reverse() { parallel for (int i:range(4)) a[3-i]=a[i]; }
cpu void main() { reverse(); }"""
                rev, = parse(reverse, target=target).plan
                self.assertTrue(rev.versions)
                self.assertFalse(rev.owners)
                stream = "Array<int> a(4); gpu int f(int x) { return VALUE; }"
                stream += "gpu void run() { STEP } cpu void main() { run(); }"
                for step, name in (("a=map(a,f);", "map"), ("a=scan(map(a,f));", "scan")):
                    for value, versions in (("x+1", []), ("x+a.length()", []), ("x+a[0]", [("a",False)])):
                        source = stream.replace("STEP", step).replace("VALUE", value)
                        for fuse in (True, False):
                            first, *_ = parse(source, target=target, fuse=fuse).plan
                            self.assertEqual(list(first.versions.values()), versions, (name, value))
                            self.assertFalse(first.owners)
                scatter, = parse(SCATTER,target=target).plan
                self.assertEqual(list(scatter.owners.values()),["b"])

    def test_analyze(self):
        from compiler.frontend import parse
        with self.assertRaisesRegex(ValueError, "E0103"):
            parse(REGION.replace("Array<int> src, Array<int>& dst", "auto src, auto dst")
                  .replace("twice(arg,&arg)", "twice(arg,arg)"))
        for source, _ in VALID:
            with self.subTest(source=source):
                parse(source)
        for source in INVALID:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "E0103"):
                parse(source)

    def test_borrows(self):
        from compiler.frontend import parse
        for name, (functions, call) in CONFLICTS.items():
            source = borrows(functions, call)
            if "auto" not in functions:
                self.assertEqual(evaluate(source), ([], "E0103"), name)
            for target in ("cpu-ref", "vulkan"):
                for fuse in (True, False):
                    place = r"2:\d+ in again" if name == "region" else r"\d:19 in main"
                    with self.subTest(name, target=target, fuse=fuse), self.assertRaisesRegex(ValueError, "E0103.*" + place):
                        parse(source, target=target, fuse=fuse)
        for name, (functions, call, expected) in SEPARATE.items():
            source = borrows(functions, call)
            if "auto" not in functions:
                self.assertEqual(evaluate(source), (expected, None), name)
            with self.subTest(name):
                self.assertEqual(observe(source, "native", {}), (expected, None))
                for fuse in (True, False):
                    parse(source, target="vulkan", fuse=fuse)

    def test_fluid_versions(self):
        from compiler.frontend import parse
        path = Path(__file__).resolve().parents[1] / "examples/fluid/main.vg"
        for target in ("cpu-ref", "vulkan"):
            with self.subTest(target=target):
                batches = parse(path.read_text(), source_path=path, target=target).plan
                self.assertFalse(any(b.owners for b in batches))
                # Vulkan may keep a second shader without index checks for the same update.
                self.assertEqual({(b.function, v) for b in batches for v in b.versions.values()},
                                 {(name, (field, False)) for name,field in
                                  (("relax","p"), ("advect","u"), ("advect","dye"),
                                   ("diffuse","u"), ("moveFlow","u"), ("moveInk","dye"))})

    def test_reference(self):
        for source, expected in VALID:
            with self.subTest(source=source):
                self.assertEqual(evaluate(source), (expected, None))
        self.assertEqual(evaluate(DUPLICATE), ([], "E0203"))
        for source in INVALID:
            with self.subTest(source=source):
                self.assertEqual(evaluate(source), ([], "E0103"))
