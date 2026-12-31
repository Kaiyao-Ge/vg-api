"""Both streams of an indexed mesh contribute to a steady argument."""
import unittest

from . import test_steady
from .gpu import APPLICATIONS, GpuTest
from .test_meshes import POINTS


@unittest.skipUnless("vulkan" in APPLICATIONS, "Mesh requires Vulkan")
class SteadyMeshTest(GpuTest):
    def test_indices_then_vertices(self):
        source = POINTS.split("cpu void main()")[0] + """
gpu void collect(Mesh<Point> m, Array<int>& xs) {
    parallel for (auto v : m.vertices) xs[v.id] = int(v.x);
}
cpu int first(Mesh<Point> m) {
    Array<int> xs(3);
    collect(m, &xs);
    return xs[0];
}
cpu void main() {
    Array<Point> v = points(3);
    Array<int> ids = corners(0,1,2);
    Mesh<Point> a = mesh(v, ids);
    steady int out = first(a);
    out = first(a); print(out);
    ids[1] = 2;
    a = mesh(v, ids);
    out = first(a);
    out = first(a); print(out);
    move(&a, 5);
    out = first(a); print(out);
}
"""
        values, plain = self.run_program(source.replace("steady ", ""))
        self.assertEqual(values, [1, 1, 6])
        marked = test_steady.SteadyTest.profile(self, source, "vulkan", values, 2, first=1, inputs=2)
        self.assertEqual((plain["dispatches"], marked["dispatches"]), (6, 4))
