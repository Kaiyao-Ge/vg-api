"""Record the programs of all tests, and compare what two compilers make of them."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import demo
from compiler.frontend import PLACES, read
from compiler.targets import TARGETS
from compiler.text import ENTRIES, read as read_text
from .differential import cases
from .programs import follow, parse

CORPUS = demo.HERE / "build/corpus"
PROGRAMS, CASES = CORPUS / "programs", CORPUS / "cases"


def generated():
    """The examples and random programs, for every target."""
    seeds = range(40)
    paths = [path for pattern in ("*.vg", "*/*.vg") for path in demo.EXAMPLES.glob(pattern)]
    plate = demo.EXAMPLES / "thermal/plate.vg"
    programs = [*((read(path), {"source_path": path}) for path in paths),
                (read(plate), {"source_path": plate, "exports": ["measure", "advance"]}),
                *((source, {}) for _, source in cases(seeds, seeds, seeds, seeds))]
    for source, options in programs:
        for target in TARGETS:
            for fuse in (True, False):
                with suppress(ValueError):
                    parse(source, target=target, fuse=fuse, **options)


def record(jobs, names):
    shutil.rmtree(PROGRAMS, ignore_errors=True)
    PROGRAMS.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=str(demo.HERE / "tests/hook"), VG_CORPUS=str(PROGRAMS))
    tests = subprocess.run([sys.executable, "-B", "-m", "tests", "-j", str(jobs), *names], cwd=demo.HERE, env=env)
    subprocess.run([sys.executable, "-B", "-c", "from tests.corpus import generated; generated()"], cwd=demo.HERE,
                   env=env, check=True)
    print(len(list(PROGRAMS.iterdir())), "programs")
    return tests.returncode


def place(name, entry):
    """Where the program is now. Files of the source tree keep their places, all others are written again."""
    path, root = entry["options"].get("source_path"), Path(entry["root"])

    def kept(p):
        return Path(p).is_relative_to(root) and not Path(p).is_relative_to(root / "build")

    if not path or not Path(path).is_absolute():
        return path and Path(path)
    if kept(path):
        return demo.HERE / Path(path).relative_to(root)
    files = {path: entry["source"].encode("utf8")} | {p: data.encode("latin-1") for p, data in entry["files"].items()}
    files = {Path(p): data for p, data in files.items() if not kept(p)}
    top = os.path.commonpath([p.parent for p in files])
    for p, data in files.items():
        new = CORPUS / "now" / name / p.relative_to(top)
        new.parent.mkdir(parents=True, exist_ok=True)
        new.write_bytes(data)
    return CORPUS / "now" / name / Path(path).relative_to(top)


def load(name):
    os.environ.pop("VG_VALIDATE", None)
    entry = json.loads((PROGRAMS / (name + ".json")).read_bytes())
    options = entry["options"] | {"source_path": place(name, entry)}
    if options.get("target") == "cpu-ref":
        options["target"] = "native"  # Its name when older programs were recorded.
    return entry, options


def files(name):
    """All that the compiler writes for one program. The folder of the source tree must not matter."""
    entry, options = load(name)
    found = follow(entry["source"], "source", entry["end"], options)
    for root in (demo.HERE.as_posix(), str(demo.HERE)):
        found = {file: data.replace(root.encode(), b"ROOT") for file, data in found.items()}
    return found


def answer(name):
    return {file: data.decode() if file in ("error", "crash") else hashlib.sha256(data).hexdigest()[:16]
            for file, data in files(name).items()}


def case(name):
    """A program with all its files, for the compiler in C++: the name and length of each part, then its bytes."""
    entry, options = load(name)
    parts = {option: str(value).encode() for option, value in options.items() if option != "exports" and value is not None}
    parts |= {"source": entry["source"].encode(), "exports": " ".join(options.get("exports", ())).encode(),
              "end": entry["end"].encode()} | follow(entry["source"], "source", entry["end"], options)
    (CASES / name).write_bytes(b"".join(f"{part} {len(data)}\n".encode() + data for part, data in parts.items()))


def check(name):
    """The entries from which the compiler does not come to the same end."""
    entry, options = load(name)
    direct = follow(entry["source"], "source", entry["end"], options)
    wrong = ["crash"] if "crash" in direct else []
    for start in ENTRIES:
        if text := direct.get(start + ".ir"):
            before = {p + ".ir" for p in PLACES[:PLACES.index(start)]}
            expected = {file: data for file, data in direct.items() if file not in before}
            if follow(read_text(text.decode()), start, entry["end"], options) != expected:
                wrong.append(start)
    return wrong


def each(work, jobs):
    names = sorted(path.stem for path in PROGRAMS.glob("*.json"))
    with ProcessPoolExecutor(jobs) as pool:
        return dict(zip(names, pool.map(work, names, chunksize=8)))


def report(kinds):
    for kind, names in sorted(kinds.items(), key=lambda item: -len(item[1])):
        print(f"{len(names):6} {kind}", *names[:4 * (kind != "same")])
    return bool(kinds.keys() - {"same"})


def compare(old, new):
    old, new = (json.loads(path.read_bytes()) for path in (old, new))
    kinds = defaultdict(list)
    for name in sorted(old.keys() | new.keys()):
        a, b = old.get(name, {}), new.get(name, {})
        kinds[" ".join(sorted(f for f in a.keys() | b.keys() if a.get(f) != b.get(f))) or "same"].append(name)
    return report(kinds)


def main():
    cli = argparse.ArgumentParser(prog="python -m tests.corpus", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    add = commands.add_parser
    cmd = add("record", help="run the tests and keep every program that they compile")
    cmd.add_argument("names", nargs="*", help="only these tests")
    add("check", help="continue every program from its texts")
    add("answer", help="write a hash of every file of every program").add_argument("out", type=Path)
    add("cases", help="write every program with all its files, for tests/port.cpp")
    cmd = add("compare", help="compare two answers")
    cmd.add_argument("old", type=Path)
    cmd.add_argument("new", type=Path)
    cmd = add("show", help="write the files of one program")
    cmd.add_argument("name")
    cmd.add_argument("out", type=Path)
    for name in ("record", "check", "answer", "cases"):
        commands.choices[name].add_argument("-j", type=int, default=4, metavar="N", help="worker processes")
    args = cli.parse_args()
    if args.command == "record":
        return record(args.j, args.names)
    if args.command == "compare":
        return compare(args.old, args.new)
    if args.command == "check":
        kinds = defaultdict(list)
        for name, wrong in each(check, args.j).items():
            kinds["wrong at " + ", ".join(wrong) if wrong else "same"].append(name)
        return report(kinds)
    if args.command == "answer":
        answers = each(answer, args.j)
        args.out.write_text(json.dumps(answers, indent=0, sort_keys=True), encoding="utf8")
        rejected, crashed = (sum(kind in found for found in answers.values()) for kind in ("error", "crash"))
        print(len(answers), "programs,", rejected, "rejected,", crashed, "crashed")
        return crashed > 0
    if args.command == "cases":
        shutil.rmtree(CASES, ignore_errors=True)
        CASES.mkdir()
        print(len(each(case, args.j)), "programs")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for file, data in files(args.name).items():
        (args.out / file).write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
