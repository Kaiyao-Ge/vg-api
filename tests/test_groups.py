"""Sums, counts and grouping by an integer key with lib/groups.vg. docs/library.md describes the same behaviour."""
import unittest

from . import tools
from .differential import observe
from .gpu import APPLICATIONS

IMPORT = f'import "{(tools.LIB / "groups.vg").as_posix()}";\n'

SMALL = """
    Array<int> keys = {2, 0, 2, 1, 0};
    Array<float> values = {1.5, 2.5, 4.0, 8.0, 16.0};
    Array<int> whole = {1, 2, 3, 4, 5};
"""

# Whole numbers up to 15 in a float, so that every order of adding them gives the same sum.
MANY = """
    int n = %d;
    int groups = %d;
    Array<int> keys(n);
    Array<float> values(n);
    Array<int> whole(n);
    Array<float> expected(groups);
    Array<int> expectedWhole(groups);
    Array<int> expectedCount(groups);
    int state = 1;
    for (int i = 0; i < n; ++i) {
        state = (state * 75 + 74) %% 65537;
        int key = state %% groups;
        keys[i] = key;
        whole[i] = state %% 16;
        values[i] = float(state %% 16);
        expected[key] += values[i];
        expectedWhole[key] += whole[i];
        expectedCount[key] += 1;
    }
    int wrong = 0;
"""

# Filters that give arrays whose length only the GPU knows at first. Nothing is negative in EMPTY.
FILTERS = """
gpu bool kept(int x) { return x >= 0; }
gpu bool keptValue(float x) { return x >= 0.0; }
gpu Array<int> keep(Array<int> a) { return filter(a, kept); }
gpu Array<float> keepValues(Array<float> a) { return filter(a, keptValue); }
"""


def run(body, target, helpers=""):
    """The numbers that the program prints, and the code of the error that ended it, if any."""
    return observe(IMPORT + helpers + "cpu void main() {" + body + "}\n", target, {})


class GroupsTest(unittest.TestCase):
    def check(self, body, expected, helpers=""):
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(run(body, target, helpers), (expected, None))

    def fails(self, body, code, helpers=""):
        for target in APPLICATIONS:
            with self.subTest(target=target):
                self.assertEqual(run(body, target, helpers)[1], code)

    def test_float_sums(self):
        """A group without elements has the sum 0."""
        self.check(SMALL + """
            Array<float> sums = sumByKey(keys, values, 4);
            for (int k = 0; k < 4; ++k) print(sums[k]);""", [18.5, 8, 5.5, 0])

    def test_int_sums(self):
        self.check(SMALL + """
            Array<int> sums = sumByKey(keys, whole, 4);
            for (int k = 0; k < 4; ++k) print(sums[k]);""", [7, 4, 4, 0])

    def test_counts(self):
        self.check(SMALL + """
            Array<int> counts = countByKey(keys, 4);
            for (int k = 0; k < 4; ++k) print(counts[k]);""", [2, 1, 2, 0])

    def test_groups_keep_input_order(self):
        """order lists the elements group after group, starts has one more element than there are groups."""
        self.check(SMALL + """
            Groups g = groupByKey(keys, 4);
            for (int i = 0; i < 5; ++i) print(g.order[i]);
            for (int k = 0; k < 5; ++k) print(g.starts[k]);""", [1, 4, 3, 0, 2, 0, 2, 3, 5, 5])

    def test_many_elements_match_a_sequential_loop(self):
        """Ten thousand elements take several blocks. 300 groups make a block longer than the shortest one."""
        for groups in (7, 300):
            with self.subTest(groups=groups):
                self.check(MANY % (10000, groups) + """
                    Array<float> sums = sumByKey(keys, values, groups);
                    Array<int> wholeSums = sumByKey(keys, whole, groups);
                    Array<int> counts = countByKey(keys, groups);
                    for (int k = 0; k < groups; ++k) {
                        if (sums[k] != expected[k]) wrong += 1;
                        if (wholeSums[k] != expectedWhole[k]) wrong += 1;
                        if (counts[k] != expectedCount[k]) wrong += 1;
                    }
                    print(wrong);""", [0])

    def test_gpu_loop_over_each_group(self):
        """The example of docs/library.md: a gpu function takes the groups and runs one loop for each of them."""
        self.check(SMALL + """
            Groups g = groupByKey(keys, 3);
            Array<float> result(3);
            largest(g, values, &result);
            for (int k = 0; k < 3; ++k) print(result[k]);""", [16, 8, 4], """
gpu void largest(Groups g, Array<float> values, Array<float>& result) {
    parallel for (int k : range(result.length())) {
        float best = 0.0;
        for (int j = g.starts[k]; j < g.starts[k + 1]; ++j) best = max(best, values[g.order[j]]);
        result[k] = best;
    }
}
""")

    def test_repeated_calls_start_from_zero(self):
        """Each call adds into new rows. A sum must not hold what an earlier call left in storage that is used again."""
        self.check(MANY % (3000, 5) + """
            for (int turn = 1; turn <= 4; ++turn) {
                Array<float> scaled(n);
                for (int i = 0; i < n; ++i) scaled[i] = values[i] * float(turn);
                Array<float> sums = sumByKey(keys, scaled, groups);
                for (int k = 0; k < groups; ++k) {
                    if (sums[k] != expected[k] * float(turn)) wrong += 1;
                }
            }
            print(wrong);""", [0])

    def test_many_elements_are_grouped(self):
        """Every element lies in the stretch of its key, and a stretch lists its elements in rising order."""
        for groups in (1, 37, 64):
            with self.subTest(groups=groups):
                self.check(MANY % (5000, groups) + """
                    Groups g = groupByKey(keys, groups);
                    if (g.order.length() != n || g.starts.length() != groups + 1) wrong += 1;
                    if (g.starts[0] != 0 || g.starts[groups] != n) wrong += 1;
                    for (int k = 0; k < groups; ++k) {
                        if (g.starts[k + 1] - g.starts[k] != expectedCount[k]) wrong += 1;
                        for (int j = g.starts[k]; j < g.starts[k + 1]; ++j) {
                            if (keys[g.order[j]] != k) wrong += 1;
                            if (j > g.starts[k] && g.order[j] <= g.order[j - 1]) wrong += 1;
                        }
                    }
                    print(wrong);""", [0])

    def test_filter_results_are_inputs(self):
        self.check("""
            Array<int> a = {3, -1, 0, 3, -5, 1};
            Array<float> b = {1.5, -1.0, 2.5, 4.0, -1.0, 8.0};
            Array<int> keys = keep(a);
            Array<float> values = keepValues(b);
            Array<float> sums = sumByKey(keys, values, 4);
            Array<int> counts = countByKey(keys, 4);
            Groups g = groupByKey(keys, 4);
            for (int k = 0; k < 4; ++k) print(sums[k]);
            for (int k = 0; k < 4; ++k) print(counts[k]);
            for (int i = 0; i < 4; ++i) print(g.order[i]);
            for (int k = 0; k < 5; ++k) print(g.starts[k]);""",
                   [2.5, 8, 0, 5.5, 1, 1, 0, 2, 1, 3, 0, 2, 0, 1, 2, 2, 4], FILTERS)

    def test_empty_input(self):
        """No element is left after the filter. Every sum and count is 0, and no group has an element."""
        self.check("""
            Array<int> a = {-2, -2, -2};
            Array<float> b = {-1.0, -1.0, -1.0};
            Array<int> keys = keep(a);
            Array<float> values = keepValues(b);
            Array<float> sums = sumByKey(keys, values, 3);
            Array<int> wholeSums = sumByKey(keys, keys, 3);
            Array<int> counts = countByKey(keys, 3);
            Groups g = groupByKey(keys, 3);
            print(g.order.length());
            for (int k = 0; k < 4; ++k) print(g.starts[k]);
            for (int k = 0; k < 3; ++k) { print(sums[k]); print(wholeSums[k]); print(counts[k]); }""",
                   [0] * 14, FILTERS)

    def test_float_values_must_be_as_many_as_keys(self):
        """Without the check, values after the last key would be left out silently."""
        for values in ("{1.0, 2.0, 100.0}", "{1.0}"):
            with self.subTest(values=values):
                body = """Array<int> keys = {0, 1}; Array<float> values = %s;
                    Array<float> sums = sumByKey(keys, values, 2); print(sums[0]);"""
                for target in APPLICATIONS:
                    with self.subTest(target=target):
                        message = observe(IMPORT + "cpu void main() {" + body % values + "}\n", target, {},
                                          diagnostic=True)[1]
                        self.assertRegex(message, r"^E0301 .*sumByKey.*2 keys and %d values" % values.count(".0"))

    def test_int_values_must_be_as_many_as_keys(self):
        for values in ("{1, 2, 100}", "{1}"):
            with self.subTest(values=values):
                self.fails("""Array<int> keys = {0, 1}; Array<int> values = %s;
                    Array<int> sums = sumByKey(keys, values, 2); print(sums[0]);""" % values, "E0202")

    def test_key_outside_the_groups(self):
        """600 elements take three blocks. The key 2 of two groups must not count as key 0 of the next block."""
        start = """
            Array<int> keys(600);
            Array<float> values(600);
            keys[%d] = %d;"""
        calls = {"float": "Array<float> sums = sumByKey(keys, values, 2); print(sums[0]);",
                 "int": "Array<int> sums = sumByKey(keys, keys, 2); print(sums[0]);",
                 "count": "Array<int> counts = countByKey(keys, 2); print(counts[0]);",
                 "group": "Groups g = groupByKey(keys, 2); print(g.starts[1]);"}
        for (name, call), (at, key) in ((c, k) for c in calls.items() for k in ((0, 2), (300, -1))):
            with self.subTest(call=name, key=key):
                self.fails(start % (at, key) + call, "E0201")

    def test_group_count_must_be_positive(self):
        """Also when there is no element to put into a group."""
        calls = {"float": "Array<float> sums = sumByKey(keys, values, 0); print(sums.length());",
                 "int": "Array<int> sums = sumByKey(keys, whole, 0); print(sums.length());",
                 "count": "Array<int> counts = countByKey(keys, 0); print(counts.length());",
                 "group": "Groups g = groupByKey(keys, 0); print(g.starts.length());"}
        for name, call in calls.items():
            with self.subTest(call=name):
                self.fails(SMALL + call, "E0202")
        empty = """
            Array<int> a = {-2, -2};
            Array<float> b = {-1.0, -1.0};
            Array<int> keys = keep(a);
            Array<int> whole = keep(a);
            Array<float> values = keepValues(b);"""
        for name, call in calls.items():
            with self.subTest(call=name, keys="empty"):
                self.fails(empty + call, "E0202", FILTERS)
