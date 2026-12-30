"""Per-call demand for the array fields of a returned record."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from . import tools


def plan(source, target="native"):
    output = subprocess.check_output([tools.VG, "check", source, "--target", target, "--plan"], timeout=60)
    return json.loads(output)["entries"][0]


class DemandTest(unittest.TestCase):
    def test_two_readers_in_one_function(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "pair.vg"
            source.write_text("""
struct Pair { Array<int,2> left; Array<int,2> right; };
cpu Pair makePair() {
    Array<int,2> x(4,4);
    Array<int,2> y(4,4);
    return Pair{x,y};
}
cpu int readRight(Pair p) { return p.right[1,2]; }
cpu void main() {
    Pair a = makePair();
    for (int i=0; i<4; ++i) print(a.left[2,i]);
    Pair b = makePair();
    print(readRight(b));
    Pair c = makePair();
    Array<int,2> replacement(4,4);
    c.left = replacement;
    print(c.left[2,1]);
    Array<int,2> copy = c.right;
    print(c.right[2,1]);
    print(copy[1,3]);
}
""", encoding="utf8")
            first, second, third = plan(source)["demand"]
        left, = first["mayRead"]
        right, = second["mayRead"]
        self.assertEqual((left["array"], right["array"]), ("a_left", "b_right"))
        self.assertEqual(first["otherReaders"], [right["parameter"]])
        self.assertEqual(second["otherReaders"], [left["parameter"]])
        self.assertIn("loads", left)
        self.assertNotIn("loads", right)
        copied, = third["mayRead"]
        self.assertEqual(copied["array"], "c_right")
        self.assertNotIn("loads", copied)

    def test_recursive_helper_and_loop_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "loops.vg"
            source.write_text("""
struct Pair { Array<int> left; Array<int> right; };
Array<int> key = {0,1,2,3};
gpu void gather(Array<int> src, Array<int>& dst) {
    parallel for (int i : range(4)) dst[i] = src[key[i]];
}
cpu void helper(Array<int> src, Array<int>& dst, int n) {
    if (n>0) helper(src,&dst,n-1); else gather(src,&dst);
}
cpu Pair makePair() {
    Array<int> x(4);
    Array<int> y(4);
    helper(x,&y,1);
    return Pair{x,y};
}
cpu void main() {
    Pair a = makePair();
    int k=0;
    while (k<4 && a.left[k]<10) { print(a.left[k]); ++k; }
    for (int i=a.left[0]; i<3 && a.right[i]<10; i+=1+a.right[0]) print(i);
}
""", encoding="utf8")
            entry = plan(source)
        call, = entry["demand"]
        batch, = call["checkedBatches"]
        self.assertEqual(entry["plan"][batch]["function"], "gather")
        left, right = call["mayRead"]
        test, body, init = left["loads"]
        self.assertEqual(init["loops"], [])
        self.assertEqual(test["loops"][0]["op"], "while")
        self.assertEqual(test["loops"][0]["part"], "test")
        self.assertEqual(body["loops"][0]["part"], "body")
        self.assertEqual([load["loops"][0]["part"] for load in right["loads"]], ["test", "step"])

    def test_gpt(self):
        for target in ("native", "vulkan"):
            entry = plan(tools.EXAMPLES / "compute/gpt/main.vg", target)
            calls = {d["site"]["function"]: d for d in entry["demand"] if d["function"] == "forward"}
            generation = calls["nextByte"]
            logits, = generation["mayRead"]
            self.assertEqual(logits["array"], "a_logits")
            load, = logits["loads"]
            self.assertRegex(load["index"], r"index\(-\(-\(length:.*first:.*1:.*v:")
            loop, = load["loops"]
            self.assertIn("0:", loop["init"])
            self.assertIn("member V", loop["test"])
            self.assertIn("1:", loop["step"])
            probs, = calls["validate"]["mayRead"]
            self.assertEqual(probs["array"], "a_probs")
            self.assertIn(probs["parameter"], generation["otherReaders"])
            training = {read["array"] for read in calls["train"]["mayRead"]}
            self.assertTrue({"a_probs", "a_lnf", "a_att"} <= training)
            self.assertNotIn("a_logits", training)
            self.assertEqual(generation["policy"], "combined")
            checked = {entry["plan"][i]["function"] for i in generation["checkedBatches"]}
            self.assertTrue({"head", "softmax"} <= checked)
