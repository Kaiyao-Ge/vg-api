"""Exercise the GPT example with local texts and checkpoints."""
import os
from pathlib import Path
import re
import struct
import tempfile
import unittest

from . import tools
from .cases import each
from .differential import observe
from .test_app import APPLICATIONS, build, run

GPT = tools.example("gpt")
SMOKE = b"ababa\nbabab\n"


class GptTest(unittest.TestCase):
    @each(APPLICATIONS)
    def test_projection_layouts(self, target):
        """Check both layers, an offset in the weight vector, and the transpose after a weight update."""
        source = f'import "{(GPT/"layers.vg").as_posix()}";' + """
cpu void main() {
    Array<float,3> x(2,1,3); Array<float,3> y(2,1,2); Array<float,2> logits(1,4);
    Array<float> w(17);
    for (int j=0; j<w.length(); ++j) w[j]=j;
    for (int l=0; l<2; ++l) for (int i=0; i<3; ++i) x[l,0,i]=1+3*l+i;
    for (int step=0; step<2; ++step) {
        Array<float> t=columns(w,1,3,4);
        for (int l=0; l<2; ++l) {
            linear(x,w,1,l,&y);
            for (int o=0; o<2; ++o) print(int(y[l,0,o]));
            linear(x,w,1,l,t,&y);
            for (int o=0; o<2; ++o) print(int(y[l,0,o]));
        }
        head(x,t,0,1,4,&logits);
        for (int v=0; v<4; ++v) print(int(logits[0,v]));
        w[9]=1;
    }
}
"""
        expected = []
        weights = list(range(17))

        def dot(l, v):
            return sum((1+3*l+i) * weights[1+3*v+i] for i in range(3))

        for _ in range(2):
            for l in range(2):
                expected.extend([dot(l, v)+weights[13+v] for v in (2*l, 2*l+1)]*2)
            expected.extend(dot(0, v) for v in range(4))
            weights[9] = 1
        self.assertEqual(observe(source, target, {}), (expected, None))

    def execute(self, exe, target, *args, error=None):
        result = run(exe, target, *args, timeout=60)
        self.assertNotRegex(result.stdout + result.stderr, "VUID-|SYNC-HAZARD|Validation Error")
        if error:
            self.assertNotEqual(result.returncode, 0, args)
            self.assertIn("VG E0301", result.stderr)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            return re.findall(r"(?m)^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?$", result.stdout)

    def test_batches(self):
        """Inspect the actual tokens and targets without training a main model."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, text = root/"batches.vg", root/"text"
            source.write_text(f'import "{(GPT/"data.vg").as_posix()}";\n' + """
cpu void main() {
    Config c = config(argument(0));
    Text text = loadText(argument(0),argument(1),parseInt(argument(2)));
    Array<int> tokens(c.B*c.T);
    Array<int> targets(c.B*c.T);
    batch(c,text,parseInt(argument(3)),&tokens,&targets);
    print(text.bytes.length());
    for (int i=0; i<tokens.length(); ++i) {
        print(tokens[i]);
        print(targets[i]);
    }
}
""", encoding="utf8")
            exe = build(root, source, "native")

            def check(name, validation, k, size, tokens, targets):
                values = list(map(int, self.execute(exe, "native", name, text, str(validation), str(k))))
                self.assertEqual(values[0], size)
                self.assertEqual(bytes(values[1::2]), tokens)
                self.assertEqual(bytes(values[2::2]), targets)

            # With one extra byte the ninth training batch gets its last target.
            train = b"".join(bytes([i])*1024 for i in b"ABCDEFGHI")
            rest = b"V"*1024 + b"Z"
            for extra, ninth in ((b"", train[:1025]), (b"T", train[-1024:] + b"T")):
                text.write_bytes(train + extra + rest)
                size = len(train) + len(extra)
                check("main", 0, 7, size, b"H"*1024, b"H"*1023 + b"I")
                check("main", 0, 8, size, ninth[:-1], ninth[1:])
                check("main", 1, 0, len(rest), rest[:-1], rest[1:])

            text.write_bytes(SMOKE)
            for validation in (0, 1):
                check("smoke", validation, 1, len(SMOKE), b"abab" + b"baba", b"baba" + b"abab")

            text.write_bytes(b"A"*10240)
            self.execute(exe, "native", "main", text, "1", "0", error="shorter than one batch")
            for invalid in (b"ababaXbabab\n", b"ababa\nbababX", b"ababa\nbab\nb\n", SMOKE[:-1], SMOKE*10):
                with self.subTest(smoke=invalid):
                    text.write_bytes(invalid)
                    self.execute(exe, "native", "smoke", text, "0", "0", error="Invalid smoke text")

    @each(APPLICATIONS)
    def test_training_and_recovery(self, target):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            exe = build(root, GPT/"main.vg", target)
            text, state, whole = root/"text", root/"state.f32", root/"whole.f32"

            def gpt(*args, error=None):
                return self.execute(exe, target, *args, error=error)

            with self.subTest("main must never use the smoke format"):
                text.write_bytes(b"A"*65 + b"\n" + b"B"*990)
                gpt("train", "main", "1", text, state, error="shorter than one batch")
                self.assertFalse(state.exists())

            text.write_bytes(SMOKE)
            first, last = gpt("train", "smoke", "10", text, whole)
            self.assertLess(float(last), float(first))
            gpt("train", "smoke", "7", text, state)
            self.assertEqual(struct.unpack_from("<2f", state.read_bytes(), 40), (7, 7))
            files = set(root.iterdir())
            gpt("resume", "smoke", "10", text, state, state)
            self.assertEqual(set(root.iterdir()), files)
            saved = state.read_bytes()
            self.assertEqual(saved, whole.read_bytes())
            self.assertEqual(struct.unpack_from("<2f", saved, 40), (10, 10))
            self.assertEqual(gpt("validate", "smoke", text, state), [last])
            generated = bytes(map(int, gpt("generate", "smoke", state, "ab", "12")))
            self.assertEqual(len(generated), 12)
            self.assertEqual(state.read_bytes(), saved)

            with self.subTest("failed rename"):
                blocked = root/"directory"
                blocked.mkdir()
                (blocked/"keep").write_bytes(saved)
                files = set(root.iterdir())
                gpt("resume", "smoke", "10", text, state, blocked, error="Cannot replace")
                self.assertEqual((blocked/"keep").read_bytes(), saved)
                if os.name == "nt":
                    with state.open("rb"):
                        gpt("resume", "smoke", "11", text, state, state, error="Cannot replace")
                    self.assertEqual(state.read_bytes(), saved)
                self.assertEqual(set(root.iterdir()), files)

            with self.subTest("update count limit"):
                limit = bytearray(saved)
                struct.pack_into("<2f", limit, 40, 16777215, 16777215)
                state.write_bytes(limit)
                gpt("resume", "smoke", "16777216", text, state, state, error="16777215")
                self.assertEqual(state.read_bytes(), limit)

            # A finite final norm bias makes the second moment overflow in the last segment.
            weights = root/"weights.f32"
            data = bytearray(2968*4)
            struct.pack_into("<f", data, 2960*4, 1e22)
            weights.write_bytes(data)
            gpt("train", "smoke", "0", text, state, weights)
            before = state.read_bytes()
            self.assertEqual(len(before), (12 + 3*2968)*4)
            loss = gpt("validate", "smoke", text, state)
            self.assertAlmostEqual(float(loss[0]), 5.54518, places=4)
            files = set(root.iterdir())
            gpt("resume", "smoke", "1", text, state, state, error="Nonfinite float")
            self.assertEqual(state.read_bytes(), before)
            self.assertEqual(gpt("validate", "smoke", text, state), loss)
            self.assertEqual(set(root.iterdir()), files)
