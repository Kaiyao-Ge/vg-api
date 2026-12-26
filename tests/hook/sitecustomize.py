"""Write down every program that a process gives to the VG compiler. Python runs this if PYTHONPATH has its folder."""
from contextlib import suppress
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


class Finder:
    """The compiler may be a copy that a test made, so wait until the process imports one."""
    def find_spec(self, name, path=None, target=None):
        if name != "compiler.frontend":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        load = spec.loader.exec_module
        spec.loader.exec_module = lambda module: (load(module), watch(module))
        return spec


def watch(frontend):
    compile = frontend.compile

    def recorded(program, start, end, **options):
        if start == "source":
            note(frontend.LIB, program, end, options)
        return compile(program, start, end, **options)

    frontend.compile = recorded


def imports(path, source, lib, found):
    for name in re.findall(r'\bimport\s+"([^"\n]+)"\s*;', source):
        with suppress(OSError, RuntimeError, ValueError):  # A program may be wrong here too.
            child = (path.parent / name).resolve()
            if child.parent != lib and str(child) not in found:
                data = child.read_bytes()
                found[str(child)] = data.decode("latin-1")
                imports(child, data.decode("utf8", "replace"), lib, found)
    return found


def note(lib, source, end, options):
    path = options.get("source_path")
    files = imports(Path(path).resolve(), source, lib, {}) if path else {}
    options = {name: str(value) if isinstance(value, Path) else value for name, value in options.items()}
    data = json.dumps({"source": source, "end": end, "options": options, "files": files, "root": str(lib.parent)},
                      sort_keys=True).encode()
    file = Path(os.environ["VG_CORPUS"]) / (hashlib.sha256(data).hexdigest()[:24] + ".json")
    if not file.exists():
        file.write_bytes(data)


sys.meta_path.insert(0, Finder())
