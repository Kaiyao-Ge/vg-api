"""CPU array prefixes, delayed writable positions and their independent source model."""
from pathlib import Path
import tempfile
import unittest

from .differential import launched, observe
from .gpu import APPLICATIONS
from .programs import parse
from .reference import evaluate
from .test_app import build, run


ARRAYS = """
cpu int tick(int n) { print(n); return n; }
cpu void pair(Array<int>& a, Array<int>& b) { a[0]=4; b[0]=9; }
cpu void nested(Array<int,2>& plane, Array<int>& row) { pair(&plane[0],&row); }
cpu void replace(Array<int>& a, Array<int> b) { a=b; }
cpu Array<int> previous(Array<int>& a, Array<int> b) {
    Array<int> old=a;
    a=b;
    return old;
}
cpu void combine(Array<int> src, Array<int>& dst) {
    dst[0]=71;
    dst[1]=src[0];
}
cpu Array<int> take(Array<int,3> a, int i) { return a[1][i]; }
cpu void main() {
    Array<int,3> a(2,3,5);
    BODY
}
"""

ORDER = """
cpu int tick(int i) { print(i); return i; }
cpu int resize(Array<int,2>& a, int n) {
    print(7);
    Array<int,2> b(n,4);
    a=b;
    return 0;
}
cpu Array<int> rhs(Array<int,2>& a, int n) {
    resize(&a,n);
    return {1,2,3,4};
}
cpu void use(Array<int>& row, int n) { print(row.length()); row[3]=6; }
cpu void read(Array<int> row, int n) { print(100); }
cpu void main() {
    Array<int,2> a(2,3);
    BODY
}
"""

ENTRY = """
gpu void fill(Array<int>& y, int k) {
    parallel for (int i:range(y.length())) y[i]=k+i;
}
gpu void scale(Array<int> x, int k, Array<int>& y) {
    parallel for (int i:range(y.length())) y[i]=x[i]*k;
}
gpu void corner(Array<int,2> x, Array<int,2>& y) {
    parallel for (int i, int j:range(y.length(0),y.length(1))) y[i,j]=x[i,j]+10*i+j;
}
cpu void wrapper(Array<int,2>& m, int i) { scale(m[i],3,&m[i]); }
cpu void main() {
    Array<int,3> a(2,3,5);
    a[0,0,0]=7;
    fill(&a[1,2],4);
    print(a[0,0,0]);
    Array<int,2> old=a[1];
    wrapper(&a[1],2);
    print(old[2,4]);
    print(a[1,2,4]);
    corner(a[1],&a[0]);
    print(a[0,2,4]);
    print(a[0,1,1]);
    print(a[1,1,1]);
}
"""


class PrefixTest(unittest.TestCase):
    def compare(self, source, expected, error=None):
        source = launched(source)
        self.assertEqual(evaluate(source), (expected, error))
        for target in APPLICATIONS:
            if target == "native" and "Images<" in source:
                continue
            for fuse in (False, True):
                with self.subTest(target=target, fuse=fuse):
                    self.assertEqual(observe(source, target, dict(fuse=fuse)), (expected, error))

    def test_forwarded_choice(self):
        self.compare("""
gpu void copy(Array<int> x, Array<int>& y) {
    parallel for (int i:range(y.length())) y[i]=x[i]+10;
}
cpu void wrapper(Array<int> a, Array<int> b, int p, Array<int>& y) {
    copy(p>0 ? a : b, &y);
}
cpu void main() {
    Array<int,2> a(3,2);
    Array<int> y(2);
    a[0]={1,2}; a[1]={3,4}; a[2]={5,6};
    wrapper(a[1],a[2],1,&y);
    print(y[0]); print(y[1]);
    wrapper(a[1],a[2],0,&y);
    print(y[0]); print(y[1]);
}
""", [13, 14, 15, 16])

    def test_fixed_destination_checks_active_length(self):
        program = """
gpu int twice(int v) { return 2*v; }
gpu bool pos(int v) { return v>0; }
gpu void selectSome(Array<int> x, Array<int>& y) { y=filter(x,pos); }
gpu void perform(Array<int> x, Array<int>& y) { y=map(x,twice); }
cpu void main() {
    Array<int> src={1,-1,2,3};
    Array<int> tmp(4);
    Array<int,2> m(3,3);
    m[2,0]=123;
    selectSome(src,&tmp);
    print(tmp.length());
    perform(tmp,&m[1]);
    print(m[1,0]); print(m[1,1]); print(m[1,2]); print(m[2,0]);
}
"""
        for op, values in [("map(x,twice)", [2, 4, 6]), ("scan(x)", [1, 3, 6])]:
            source = program.replace("map(x,twice)", op)
            self.compare(source, [3, *values, 123])
            for order in (True, False):
                row = "perform(tmp,&m[1]);"
                whole = "Array<int> y(4); perform(tmp,&y); print(y.length()); print(y[2]);"
                calls = row + whole if order else whole + row
                self.compare(source.replace(row, calls), [3, 3, 6, *values, 123])
            for width in (2, 4):
                self.compare(source.replace("m(3,3)", f"m(3,{width})"), [3], "E0202")

    def test_values_and_writeback(self):
        self.compare(ARRAYS.replace("BODY", """
            a[1,2]={1,2,3,4,5};
            Array<int> saved=take(a,2);
            Array<int> other=previous(&a[1][2],{10,20,30,40,50});
            combine(a[1,2],&a[1,2]);
            print(a[1][2][0]); print(a[1,2,1]); print(saved[0]); print(other[1]);
            a[0]=a[1];
            Array<int,3> b=a;
            pair(&a[0,2],&b[0,2]);
            print(a[0,2,0]); print(b[0,2,0]); print(a[1,2,0]);
            int i=1;
            nested(&a[0],&a[i,2]);
            print(a[0,0,0]); print(a[1,2,0]); print(b[0,0,0]);
            Array<int> local=i==1 ? a[1,2] : a[4,0];
            a[tick(1)][tick(2)][tick(0)]+=1;
            print(local[0]); print(a[1,2,0]);
            local={3,5}; print(local.length()); print(a[1].length(1));
        """), [71,10,1,2,4,9,71,4,9,0,1,2,0,9,10,2,5])

    def test_entry_and_reborrow(self):
        self.compare(ENTRY, [7,8,24,48,11,0])

    def test_chained_selection_order(self):
        program = """
        cpu int tick(int n) { print(n); return n; }
        cpu int reset(Array<int,3>& a) {
            print(42);
            Array<int,3> b(1,3,4);
            b[0,0,0]=511;
            a=b;
            return 0;
        }
        cpu void seen(Array<int> row) { print(row[0]); }
        cpu void change(Array<int>& row) { row[0]=91; }
        cpu void main() {
            Array<int,3> a(2,3,4);
            a[0,0,0]=13;
            BODY
        }
        """
        for body, expected in (
            ("seen(a[tick(2)][tick(5)]);", [2]),
            ("seen(a[tick(2),tick(5)]);", [2]),
            ("print(a[tick(2)][tick(5),0]);", [2]),
            ("print(a[tick(2)][tick(5)][0]);", [2]),
            ("print(a[tick(2),tick(5)][0]);", [2]),
            ("print(a[tick(2),tick(5),0]);", [2,5]),
            ("change(&a[tick(2)][tick(5)]);", [2,5]),
            ("a[tick(2)][tick(5)]={tick(7),0,0,0};", [2,5,7]),
            ("a[tick(2)][tick(5)][tick(9)]=tick(7);", [2,5,9,7]),
            ("a[tick(2)][tick(5)][tick(9)]+=tick(7);", [2,5,9]),
        ):
            with self.subTest(body=body):
                self.compare(program.replace("BODY", body), expected, "E0201")
        for body, expected in (
            ("seen(a[0][reset(&a)]);", [42,13]),
            ("print(a[0][reset(&a)][0]);", [42,13]),
            ("print(a[0,0][reset(&a)]);", [42,13]),
            ("print(a[0][0,reset(&a)]);", [42,13]),
            ("print(a[0,reset(&a),0]);", [42,511]),
            ("change(&a[0][reset(&a)]); print(a[0,0,0]);", [42,91]),
            ("a[tick(0)][tick(0)][tick(0)]+=reset(&a); print(a[0,0,0]);", [0,0,0,42,13]),
        ):
            with self.subTest(body=body):
                self.compare(program.replace("BODY", body), expected)

    def test_dynamic_aliases_and_fixed_shape(self):
        for body, expected, error in (
            ("int i=tick(1); nested(&a[i],&a[1,2]);", [1], "E0103"),
            ("pair(&a[tick(0),1],&a[0,tick(1)]);", [0,1], "E0103"),
            ("pair(&a[tick(3),1],&a[0,tick(1)]);", [3,1], "E0201"),
            ("Array<int,2> b(5,3); a[1]=b;", [], "E0202"),
            ("replace(&a[1,2],{1,2}); print(1); replace(&a[1,2],{1,2,3,4,5});", [], "E0202"),
        ):
            with self.subTest(body=body):
                self.compare(ARRAYS.replace("BODY", body), expected, error)

    def test_activation_order(self):
        for body, expected, error in (
            ("use(&a[tick(2)],resize(&a,3)); print(a[2,3]);", [2,7,4,6], None),
            ("use(&a[tick(1)],resize(&a,2)); print(a[1,3]);", [1,7,4,6], None),
            ("use(&a[tick(1)],resize(&a,1));", [1,7], "E0201"),
            ("a[tick(2)]=rhs(&a,3); print(a[2,3]);", [2,7,4], None),
            ("a[tick(1)]=rhs(&a,1);", [1,7], "E0201"),
            ("read(a[tick(2)],tick(9));", [2], "E0201"),
            ("Array<int> row=a[tick(2)]; read(row,tick(9));", [2], "E0201"),
            ("if (false && a[tick(3)].length()>0) print(6); for(int i=0;i<0;++i) read(a[tick(7)],1);", [], None),
        ):
            with self.subTest(body=body):
                self.compare(ORDER.replace("BODY", body), expected, error)
        images = ORDER.replace("Array<int,2> a(2,3);", "Images<float> a(2,1,3);").replace(
            "read(Array<int>", "read(Image<float>")
        for body in ("read(a[tick(2)],tick(9));", "Image<float> t=a[tick(2)]; read(t,tick(9));"):
            self.compare(images.replace("BODY", body), [2], "E0201")

    def test_rejected_borrows(self):
        cases = [
            ARRAYS.replace("BODY", "pair(&a[0,1],&a[0][1]);"),
            ARRAYS.replace("BODY", "nested(&a[0],&a[0,2]);"),
            ARRAYS.replace("BODY", "pair(&a[0,1,2],&a[1,1]);"),
            ORDER.replace("BODY", "read(a[0],resize(&a,3));"),
            ORDER.replace("BODY", "bad(a);") + "cpu void bad(Array<int,2> m) { use(&m[0],0); }",
            """Array<int,2> a(2,3);
               cpu void use(Array<int>& row) { print(a[1,1]); }
               cpu void main() { use(&a[0]); }""",
        ]
        for source in cases:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "E0103"):
                parse(source)
        with self.assertRaisesRegex(ValueError, "subscripts"):
            parse(ENTRY.replace("x[i,j]+10", "x[i][j]+10"))

    def test_variable_length_publication(self):
        source = """
        gpu bool positive(int x) { return x>0; }
        gpu void choose(Array<int> x, Array<int>& y) { y=filter(x,positive); }
        cpu void wrap(Array<int> x, Array<int>& y) { choose(x,&y); }
        cpu void main() { Array<int,2> m(2,3); Array<int> a={1,2,3}; wrap(a,&m[1]); }
        """
        for fn in ("choose", "wrap"):
            with self.subTest(fn=fn), self.assertRaisesRegex(ValueError, "E0103"):
                parse(source.replace("wrap(a,", fn + "(a,"))

    def test_native_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, c = root / "app.vg", root / "copy.c"
            src.write_text("""
                extern cpu void copyRow(in Array<int> x, out Array<int> y);
                cpu int tick(int i) { print(i); return i; }
                cpu void main() {
                    Array<int,2> a(3,3);
                    a[1]={1,2,3};
                    copyRow(a[1],a[2]);
                    print(a[0,0]); print(a[2,2]);
                    copyRow(a[tick(2)],a[tick(2)]);
                }""")
            c.write_text("""
                #include "vg_native.h"
                int32_t vg_ext_copyRow(vg_context* c, const int32_t* x, int32_t n, int32_t* y, int32_t m) {
                    if (n!=3 || m!=3) return vg_error(c,"wrong length");
                    for (int i=0; i<n; ++i) y[i]=x[i]+10;
                    return 0;
                }""")
            result = run(build(root, src, "native", "--native", c), "native")
            output = result.stdout + result.stderr
            self.assertIn("0\n13\n2\n2", output)
            self.assertIn("VG E0302", output)
