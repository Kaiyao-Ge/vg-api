"""A change belongs to the input value, independent of how many consumers observed it."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

from . import tools
from .gpu import APPLICATIONS, DEVICE, STORAGE, GpuTest


DIFF = """
gpu void diff(Array<int> x, Array<int>& y) {
    parallel for (int i : range(y.length())) y[i] = i==0 ? 0 : x[i]-x[i-1];
}
cpu void chain(Array<int> x, Array<int>& mid, Array<int>& y) {
    diff(x,&mid);
    diff(mid,&y);
}
"""


class ArrayChangesTest(GpuTest):
    def compare(self, source, expected, changes):
        for target in APPLICATIONS:
            for mode in ("off", "whole", "region"):
                with self.subTest(target=target, mode=mode), tempfile.TemporaryDirectory() as tmp, \
                        patch.dict(os.environ, VG_TRACE="1", VG_REUSE=mode), redirect_stdout(io.StringIO()) as output:
                    tools.render(source, Path(tmp), DEVICE or "", target=target, storage=STORAGE, fuse=False)
                    log = output.getvalue()
                    self.assertNotRegex(log, "VUID-|SYNC-HAZARD|Validation Error")
                    self.assertEqual([int(v) for v in re.findall(r"(?m)^-?\d+$", log)], expected)
                    ran = [(int(a), int(b)) for a,b in re.findall(r"vg_change .*?first=(\d+) count=(\d+)", log)]
                    self.assertEqual(ran, changes if mode == "region" else [], log[:2500])
                    if target == "vulkan":
                        self.assertRegex(log, r"\bcontrol_downloads=0\b")

    def test_changes_follow_an_object_field_and_not_its_snapshot(self):
        source = DIFF + """
struct Field { Array<int> x; Array<int> mid; Array<int> y; };
cpu Field create(int n) { Array<int> x(n); return Field{x,x,x}; }
cpu void visit(Array<Field>& rows, int k) {
    chain(rows[k].x,&rows[k].mid,&rows[k].y);
}
cpu void main() {
    Array<Field> rows = {create(129),create(513)};
    int k=1;
    visit(&rows,k);
    Array<Field> saved=rows;
    rows[k].x[300]=9;
    visit(&rows,k);
    print(rows[k].y[300]); print(rows[k].y[301]); print(rows[k].y[302]);
    print(saved[k].y[301]);
    rows[k]=create(3);
    rows[k].x[1]=2;
    visit(&rows,k);
    print(rows[k].y[2]);
}
"""
        self.compare(source, [9,-18,9,0,-4], [(300,2),(300,3)])

    def test_relative_range_across_calls_and_siblings(self):
        source = DIFF + """
cpu void main() {
    Array<int,2> x(3,513);
    Array<int,2> mid(3,513);
    Array<int,2> y(3,513);
    x[0,512]=71; x[2,0]=72;
    for (int r=0; r<3; ++r) chain(x[r],&mid[r],&y[r]);
    x[1,300]=9;
    for (int r=0; r<3; ++r) chain(x[r],&mid[r],&y[r]);
    for (int r=0; r<3; ++r) for (int i=0; i<513; ++i) print(y[r,i]);
}
"""
        rows = [[0]*513 for _ in range(3)]
        rows[0][-1], rows[1][300], rows[2][0] = 71,9,72
        for _ in range(2):
            rows = [[0]+[b-a for a,b in zip(row,row[1:])] for row in rows]
        self.compare(source, sum(rows,[]), [(300,2),(300,3)])

    def test_readers_snapshots_and_missed_versions(self):
        source = DIFF + """
cpu void main() {
    Array<int> x={1,2,3,4,5,6,7};
    Array<int> a(7); Array<int> b(7);
    diff(x,&a); diff(x,&b);
    Array<int> old=x; Array<int> saved=a;
    x[0]=10;
    diff(x,&a); diff(x,&b);
    print(a[1]); print(b[1]); print(saved[1]); print(old[0]); print(a[5]);
    x[3]=20; diff(x,&a);
    x[6]=40; diff(x,&a); diff(x,&b);
    print(a[3]); print(b[3]); print(a[6]); print(b[6]);
    x[2]=5; x[5]=4; diff(x,&a);
    print(a[2]); print(a[5]); print(a[6]);
    diff(old,&saved); print(saved[1]);
}
"""
        self.compare(source, [-8,-8,1,1,1,17,17,34,34,3,-1,36,1], [(0,2),(0,2),(3,2),(6,1)])

    def test_expansion_to_left_and_output_replacement(self):
        source = """
gpu void nextItem(Array<int> x, Array<int>& y) {
    parallel for (int i:range(y.length())) y[i] = i+1<x.length() ? x[i+1] : 17;
}
cpu void main() {
    Array<int> x={1,2,3,4,5}; Array<int> y(5);
    nextItem(x,&y); x[3]=31; nextItem(x,&y); print(y[2]);
    y[4]=123; x[1]=21; nextItem(x,&y); print(y[0]); print(y[4]);
}
"""
        self.compare(source, [31,21,17], [(2,2)])

    def test_bounded_cpu_window_with_forwarded_row(self):
        source = DIFF + """
cpu void fill(Array<int>& row) {
    for (int i=127; i<257; ++i) row[i]=i;
}
cpu void main() {
    Array<int,2> x(2,513);
    Array<int> mid(513); Array<int> y(513);
    chain(x[1],&mid,&y); fill(&x[1]); chain(x[1],&mid,&y);
    for (int i=0; i<513; ++i) print(y[i]);
}
"""
        values = [i if 127 <= i < 257 else 0 for i in range(513)]
        for _ in range(2):
            values = [0]+[b-a for a,b in zip(values,values[1:])]
        self.compare(source, values, [(127,131),(127,132)])

    def test_bound_write_and_unknown_index(self):
        source = DIFF + """
gpu void edit(Array<int>& row, int k, int enabled) {
    parallel for (int i:range(1)) if (enabled>0) row[k]=9;
}
gpu void scatter(Array<int>& row, Array<int> pos) {
    parallel for (int i:range(1)) row[pos[i]]=21;
}
cpu void main() {
    Array<int,2> x(3,131); Array<int> pos={27};
    Array<int> mid(131); Array<int> y(131);
    x[1,80]=12;
    chain(x[1],&mid,&y);
    Array<int,2> old=x;
    edit(&x[1],80,0); chain(x[1],&mid,&y); print(y[80]);
    edit(&x[1],80,1); chain(x[1],&mid,&y); print(y[80]);
    edit(&x[1],-1,0); chain(x[1],&mid,&y); print(y[81]);
    scatter(&x[1],pos); chain(x[1],&mid,&y); print(y[27]);
    print(old[1,80]); print(x[0,80]);
}
"""
        self.compare(source, [12,9,-18,21,12,0], [(80,2),(80,3)]*2)

    def test_diagnostics_keep_original_coordinates(self):
        source = """
gpu void f(Array<int> x, int k, Array<int>& y) {
    parallel for (int i:range(y.length())) y[i] = x[i]>k ? x[i+1] : 0;
}
cpu void main() {
    Array<int> x(513); Array<int> y(513);
    x[512]=4;
    f(x,4,&y); print(y[512]);
    EDIT
}
"""
        for edit in ("x[512]=5; f(x,4,&y);", "x[3]=2; f(x,3,&y);", "x[512]=5; x[2]=1; f(x,4,&y);"):
            with self.subTest(edit=edit), patch.dict(os.environ, VG_REUSE="region"):
                before,error = self.report(source.replace("EDIT", edit))
                self.assertEqual(before, (0,))
                self.assertIn("E0201", error)
                self.assertIn("513", error)

    def test_invalid_point_write_still_reports(self):
        source = DIFF + """
gpu void edit(Array<int>& row, int k) {
    parallel for (int i:range(1)) row[k]=9;
}
cpu void main() {
    Array<int,2> x(2,129); Array<int> y(129);
    diff(x[0],&y); print(y[128]); edit(&x[0],129); diff(x[0],&y);
}
"""
        before,error = self.report(source)
        self.assertEqual(before, (0,))
        self.assertIn("E0201", error)
