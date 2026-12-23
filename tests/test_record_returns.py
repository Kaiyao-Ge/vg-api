"""CPU records cross function boundaries as independent field values."""
from pathlib import Path
import re
import tempfile
import unittest

from compiler.frontend import parse
from .reference import evaluate
from .test_app import BACKENDS, build, run


STATE = """
struct State { Array<int> a; Array<int> b; int n; };
Array<int> calls(1);
cpu State make(int n) {
    calls[0]+=1;
    Array<int> a(n); a[0]=calls[0];
    return State{a,a,n};
}
cpu State copy(State s) { return s; }
cpu State change(State& s) {
    ++s.n; s.a[0]+=10;
    return s;
}
cpu State choose(int n) {
    if (n>0) return copy(make(n));
    State s = make(2);
    return s;
}
cpu int read(State s) { return s.n+s.a[0]; }
gpu void bump(Array<int>& a) {
    parallel for (int i:range(a.length())) a[i]+=1;
}
"""

PROGRAM = STATE + """
Array<int> data(4);
Array<int> kept;
gpu bool positive(int x) { return x>0; }
gpu void trim() { kept=filter(data,positive); }
cpu State filtered() { return {kept,kept,kept.length()}; }
cpu void main() {
    State s=choose(3);
    State old=copy(s);
    State changed=change(&s);
    s.a[0]=20; ++s.n;
    bump(&changed.b);
    print(old.a[0]); print(old.n); print(changed.a[0]); print(changed.b[0]);
    print(changed.n); print(s.a[0]); print(s.b[0]); print(s.n);
    s=State{s.b,s.a,s.n};
    print(s.a[0]); print(s.b[0]);
    for (int i=0; i<3; ++i) s=choose(i);
    print(s.a.length()); print(s.a[0]); print(choose(0).b[0]);
    print(make(7).a.length()); print(make(8).n); print(read(make(3)));
    State other = s.n>0 ? make(4) : make(5);
    print(other.a[0]); print(other.n); print(calls[0]);
    other.a[0]=read(make(1));
    other=change(&other);
    print(other.a[0]); print(other.n);
    other.b=make(3).a;
    print(other.b[0]); print(other.b.length());
    for (State cursor=make(1); cursor.n<3; ++cursor.n) print(cursor.n);
    data[0]=12; data[3]=19; trim();
    State saved=filtered();
    data[0]=0; trim(); bump(&saved.a);
    print(saved.a.length()); print(saved.a[1]); print(saved.b[1]);
    print(kept.length()); print(kept[0]);
}
"""
EXPECTED = [1,3,11,2,4,20,1,5,1,20,2,4,5,7,8,11,9,4,9,21,5,11,3,1,2,2,20,19,1,19]


class RecordReturnTest(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(evaluate(PROGRAM), (EXPECTED,None))
        for target in ("cpu-ref", "cuda", "vulkan"):
            with self.subTest(target=target):
                program = parse(PROGRAM, target=target)
                self.assertNotIn("State", program.records)
                self.assertNotIn("State", [p.type.name for f in program.functions.values() for p in f.params])

    def test_borrows(self):
        escape = STATE.replace("return s;", "return &s;") + "cpu void main(){copy(make(1));}"
        with self.assertRaisesRegex(ValueError, "E0103"):
            parse(escape)
        self.assertEqual(evaluate(escape), ([], "E0103"))
        for body in ("s.a[0]=0;", "s.b=s.a;", "++s.n;", "s=make(2);", "change(&s);",
                     "change(&make(2));", "bump(&make(2).a);"):
            source = STATE + "cpu void test(State s) {" + body + "} cpu void main(){test(make(1));}"
            with self.subTest(body=body):
                with self.assertRaisesRegex(ValueError, "E0103"):
                    parse(source)
                self.assertEqual(evaluate(source), ([], "E0103"))

    def test_cpu_only(self):
        for extra in ("Array<State> items(2);", "gpu State bad() {return make(1);}",
                      "gpu void bad(State s) {parallel for(int i:range(1)) calls[i]=s.n;}"):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError,"CPU scope"):
                parse(STATE + extra + "cpu void main(){}")

    def test_execution(self):
        from .test_aot import NATIVE, NativeTest
        targets = BACKENDS + (() if getattr(NativeTest, "__unittest_skip__", False) else NATIVE)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"records.vg"
            path.write_text(PROGRAM)
            for target in targets:
                with self.subTest(target=target):
                    result = run(build(Path(tmp),path,target), target)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotRegex(result.stdout+result.stderr, "VUID-|SYNC-HAZARD|Validation Error")
                    values = [int(x) for x in result.stdout.splitlines() if re.fullmatch(r"-?\d+", x)]
                    self.assertEqual(values, EXPECTED)
