"""Run with python -m tests.differential --targets cpu-ref vulkan native."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import io
import math
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

import demo
from .reference import evaluate


def generate(seed):
    """Generate a bounded program, not expected results. Vary both code and inputs."""
    r = random.Random(seed)
    size = (1, 63, 64, 65, 127, 128, 129, 257)[seed % 8]
    slope, shift = r.randint(1, 9), r.randint(-16, 16)
    term = r.choice(["a[i] + b[i]", "a[i] - b[i]", "a[i]*2 + b[i]/3"])
    project = r.choice(["x*2 + 1", "x > 0 ? x : -x", "x - 7"])
    trials = [(0, -100000), (7, 100000), (r.randrange(20), r.randint(-4, size))]
    trials += [(r.randrange(24), r.randrange(size+1)) for _ in range(3)]
    calls = "\n".join(f"    trial({offset},{limit});" for offset, limit in trials)
    return f"""Array<int> a({size});
Array<int> b({size});
Array<int> middle({size});
Array<int> c({size});
Array<int> chosen;
Array<int> mapped;
Array<int> prefix;
int total = 0;
gpu int project(int x) {{ return {project}; }}
gpu bool keep(int x, int k) {{ return x < k; }}
gpu void run(int k) {{
    parallel for (int i : range(a.length())) {{ middle[i] = {term}; }}
    parallel for (int i : range(a.length())) {{ c[i] = middle[i]*{slope} + ({shift}); }}
    chosen = filter(c,keep,k);
    mapped = map(chosen,project);
    prefix = scan(mapped);
    total = sum(mapped);
}}
cpu void trial(int offset, int limit) {{
    for (int i=0; i<a.length(); ++i) {{
        a[i] = i-offset;
        b[i] = offset-i/2;
    }}
    run(limit);
    print(total);
    print(prefix.length());
    for (int i=0; i<prefix.length(); ++i) print(prefix[i]);
    for (int i=0; i<c.length(); ++i) print(c[i]);
}}
cpu void main() {{
{calls}
}}
"""


def variants(target, extended):
    yield {}
    if target == "native":
        return
    yield {"fuse": False}
    if target == "vulkan" and extended:
        yield {"storage": "auto", "reference": True}
        yield {"storage": "device", "fuse": False}


def observe(source, target, options):
    if target != "native":
        demo.build(target)
    device = os.environ.get("VG_TEST_VULKAN", "RTX") if target == "vulkan" else ""
    with tempfile.TemporaryDirectory() as tmp:
        out, log = Path(tmp), io.StringIO()
        path = out / "case.vg"
        path.write_text(source, encoding="utf8")
        code = None
        if target == "native":
            from .test_app import build, run
            result = run(build(out, path, target), target)
            text = result.stdout + result.stderr
            failed = result.returncode != 0
        else:
            failed = False
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    demo.render(source, out, device, source_path=path, target=target, **options)
                except (subprocess.CalledProcessError, ValueError) as ex:
                    failed = True
                    print(ex)
            text = log.getvalue()
        if failed:
            found = re.search(r"(?m)^VG (E\d{4})\b", text)
            if not found:
                raise RuntimeError(text)
            code = found[1]
        if re.search(r"VUID-|SYNC-HAZARD|Validation Error", text):
            raise RuntimeError(text)
        if code is None:
            tag = {"cpu-ref": "VG cpu-ref", "native": "VG native", "vulkan": "Vulkan:"}[target]
            if tag not in text:
                raise RuntimeError("No execution evidence for " + target + "\n" + text)
        values = []
        for line in text.splitlines():
            if re.fullmatch(r"-?\d+", line):
                values.append(int(line))
            elif re.fullmatch(r"[-+]?(?:\d+\.?\d*(?:e[-+]?\d+)?|inf|nan)", line, re.I):
                values.append(float(line))
        return values, code


def mismatch(expected, actual):
    (xs, err), (ys, got) = expected, actual
    if err != got:
        return f"expected diagnostic {err}, got {got}"
    if len(xs) != len(ys):
        return f"expected {len(xs)} observations, got {len(ys)}"
    for i, (x, y) in enumerate(zip(xs, ys)):
        if isinstance(x, float):
            if math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-6):
                continue
        elif x == y:
            continue
        return f"observation {i}: expected {x}, got {y}"
    return ""


def shrink(source, fails):
    """Greedily remove entire independent trials. Never delete an arbitrary VG line."""
    for line in source.splitlines(keepends=True):
        if line.startswith("    trial("):
            candidate = source.replace(line, "", 1)
            if fails(candidate):
                source = candidate
    return source


def check(name, source, target, options):
    expected = evaluate(source)
    reason = mismatch(expected, observe(source, target, options))
    if reason:
        def fails(candidate):
            return bool(mismatch(evaluate(candidate), observe(candidate, target, options)))
        dest = demo.HERE / "build" / "differential" / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "original.vg").write_text(source, encoding="utf8")
        (dest / "reduced.vg").write_text(shrink(source, fails), encoding="utf8")
        raise AssertionError(f"{name} {target} {options}: {reason}. See {dest}")
    return len(expected[0])


def cases(seeds):
    for seed in seeds:
        yield "seed" + str(seed), generate(seed)
    from .test_access import HEAT, STEP
    from .test_composition import RETURNS
    from .test_domains import SUM, ZIP
    from .test_reference import CAPACITY, EXPLICIT, INFERRED
    from .test_values import ORDER
    for name in ("arrays", "chain", "graph", "loops", "scan", "reduce"):
        yield name, (demo.EXAMPLES / (name + ".vg")).read_text(encoding="utf8")
    yield "stencil", HEAT
    yield "lengths", SUM
    yield "zip", ZIP
    yield "explicit", EXPLICIT
    yield "inferred", INFERRED
    yield "returns", RETURNS
    yield "capacity", CAPACITY
    yield "snapshot", ORDER.replace("CALL", "show(total, change());")
    yield "float", """Array<float> a(65);
float score = 0;
gpu void run() { score = dot(a,a); }
cpu void main() {
    for (int i=0; i<a.length(); ++i) a[i] = float(i)/17.0;
    run(); print(score);
}"""
    yield "fault", STEP.replace("BODY", "if (i>0) dst[i]=src[i+1];").replace(
        "step(data", "print(42); step(data").replace("print(other[0])", "print(other[2])")
    yield "alias", STEP.replace("BODY", "dst[i] = i>0 ? src[i-1] : 0;").replace(
        "step(data, &other)", "step(data, &data)")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--targets", nargs="+", choices=("cpu-ref", "vulkan", "native"), default=["cpu-ref"])
    cli.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    cli.add_argument("--extended", action="store_true", help="also test Vulkan auto/reference and device modes")
    args = cli.parse_args()
    runs = observations = 0
    for name, source in cases(args.seeds):
        for target in args.targets:
            for options in variants(target, args.extended):
                observations += check(name, source, target, options)
                runs += 1
        print(name, "ok", runs, "runs", observations, "observations", flush=True)


if __name__ == "__main__":
    main()
