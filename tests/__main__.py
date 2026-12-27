"""Run all tests, or the named modules, classes or methods, in several processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
import json
from multiprocessing import get_context
from multiprocessing.util import Finalize
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

from . import tools

TIMES = tools.HERE / "build" / "test-times.json"


def collect(names):
    """Returns the tests by name. Exits if a name does not load."""
    loader = unittest.TestLoader()
    names = names or [path.stem for path in sorted((tools.HERE / "tests").glob("test_*.py"))]
    found, tests = [loader.loadTestsFromNames("tests." + name.removeprefix("tests.") for name in names)], {}
    if loader.errors:
        sys.exit("\n".join(loader.errors))
    for item in found:  # The list grows while suites are unpacked.
        if isinstance(item, unittest.TestSuite):
            found += item
        else:
            tests[item.id()] = item
    return tests


def start(ends):
    """Redirect all output of a worker, including the output of the programs that its tests start, to one file."""
    global log
    Finalize(None, lambda: Path(ends, str(os.getpid())).write_text(tools.stop(), encoding="utf8"), exitpriority=1)
    log = tempfile.TemporaryFile(buffering=0)
    for stream in (sys.stdout, sys.stderr):
        os.dup2(log.fileno(), stream.fileno())
        stream.reconfigure(encoding="utf8", errors="replace", line_buffering=True)


def run(name):
    log.seek(0)
    log.truncate()
    begin = time.perf_counter()
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName(name))
    log.seek(0)
    return (time.perf_counter() - begin, len(result.skipped), result.wasSuccessful(),
            log.read().decode("utf8", "replace"))


def main():
    cli = argparse.ArgumentParser(prog="python -m tests", description=__doc__)
    cli.add_argument("names", nargs="*", metavar="name", help="test_shapes, test_shapes.ShapesTest ...")
    cli.add_argument("-j", type=int, default=max(1, (os.cpu_count() or 1) // 2), metavar="N", help="worker processes")
    args = cli.parse_args()
    sys.stdout.reconfigure(errors="replace")  # The console encoding may lack characters of a report.
    if os.name == "nt":  # The CI sets these itself.
        os.environ.setdefault("VG_TEST_VULKAN", "RTX")  # Without a device, many tests leave out Vulkan.
        os.environ.setdefault("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        os.environ.setdefault("VK_LAYER_VALIDATE_SYNC", "1")
    tools.build()
    begin, tests = time.perf_counter(), collect(args.names)
    try:
        times = json.loads(TIMES.read_text())
    except (OSError, ValueError):  # The times only improve the order.
        times = {}
    order = sorted(tests, key=lambda name: -times.get(name, float("inf")))
    skipped, failures = 0, {}
    ends = tempfile.TemporaryDirectory()  # Has a file for each worker that ended.
    with ProcessPoolExecutor(args.j, get_context("spawn"), start, (ends.name,)) as pool:
        jobs = {pool.submit(run, name): name for name in order}
        for job in as_completed(jobs):
            try:
                seconds, skips, passed, text = job.result()
            except BrokenProcessPool:  # The first unfinished tests were running when the worker died.
                print("A worker process died in one of", *list(jobs.values())[:args.j], sep="\n")
                failures |= dict.fromkeys(jobs.values(), "not finished")
                break
            name = jobs.pop(job)
            times[name] = seconds
            skipped += skips
            if not passed:
                failures[name] = text
                print("FAILED", name, flush=True)
    for end in Path(ends.name).iterdir():
        if text := end.read_text(encoding="utf8"):
            failures[f"The end of worker {end.name}"] = text
    ends.cleanup()
    for name, text in failures.items():
        print(f"\n{name}\n{text}")
    print(f"{len(tests)} tests, {skipped} skipped, {len(failures)} failed in {time.perf_counter()-begin:.0f} s")
    new = TIMES.with_suffix(f".{os.getpid()}")  # Another run may write its times at the same time.
    with suppress(OSError):
        new.write_text(json.dumps(times, indent=0))
        os.replace(new, TIMES)
    sys.exit(bool(failures))


if __name__ == "__main__":
    from tests.__main__ import main  # Workers cannot import a function of the module __main__.
    main()
