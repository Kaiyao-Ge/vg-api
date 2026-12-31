"""Non-contiguous reads can involve additional arrays and helper calls that may fail."""
from pathlib import Path
import subprocess
import tempfile

from . import tools
from .differential import observe
from .gpu import APPLICATIONS, GpuTest


# A non-inlined helper can fail even if its result is unused.
WORK = """
gpu int bad(Array<float> a) {
    int t=0; for (int j=0; j<3; ++j) t+=int(a[8192+j]); return t;
}
gpu void work(Array<float> w, Array<float> v, int columns, Array<float,2>& y) {
    parallel for (int n, int o : range(y.length(0), y.length(1))) {
        float s=0; for (int i=0; i<columns; ++i) s+=EXPR; y[n,o]=s;
    }
}
cpu void main() {
    Array<float> w(8192); Array<float> v(8192); Array<float,2> y(512,128);
    for (int i=0; i<w.length(); ++i) { w[i]=1; v[i]=3; }
    work(w,v,64,&y); print(y[0,1]);
}
"""
TWO_ARRAYS = WORK.replace("EXPR", "w[o*64+i]+v[i]")
CALL = WORK.replace("EXPR", "w[o*64+i+0*bad(v)]")
OTHER_CALL = WORK.replace("EXPR", "w[o*64+i]+bad(v)")


class MatrixReadTest(GpuTest):
    def test_suffix_or_empty(self):
        for start in (63, 64):
            source = WORK.replace("EXPR", "w[o*64+i]").replace("i=0; i<columns", f"i={start}; i<columns")
            for target in APPLICATIONS:
                with self.subTest(target=target, start=start):
                    self.assertEqual(observe(source, target, {}), ([64-start], None))

    def test_repeated_definitions(self):
        # Both the analysis and the host expressions in the plan have to stay small.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "app.vg"
            for start, op in (("o", "@+@"), ("columns", "@+@"), ("columns", "min(@,@)")):
                chain = f"int x0={start};" + "".join(
                    f"int x{k+1}={op.replace('@', f'x{k}')};" for k in range(60))
                path.write_text(WORK.replace("float s=0;", chain + "float s=0;").replace("EXPR", "w[o*64+x60+i]"))
                run = subprocess.run([tools.VG, "check", path, "--target", "vulkan", "--plan", "--json"],
                                     capture_output=True, check=True, timeout=10)
                self.assertLess(len(run.stdout), 100000)

    def test_two_arrays(self):
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(observe(TWO_ARRAYS, target, {}), ([256], None))

    def test_helper_fault(self):
        # Only one invocation fails, so every target reports the same call stack and iteration.
        for source in (CALL, OTHER_CALL):
            with self.subTest(source=source):
                before, error = self.report(source.replace("y(512,128)", "y(1,1)").replace("y[0,1]", "y[0,0]"))
                self.assertRegex(error, r"(?s)^E0201 .*index 8192, length 8192.*in bad\(")
                self.assertFalse(before)
