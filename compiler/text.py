"""A program as text, to compare two compilers and to continue from there.

The tables come first: `$0` types, `@0` places in the source, then `%0` nodes, with the values of their fields in
order. The numbers count first uses. Operands and bodies come before the node that has them. Equal nodes stay apart,
except those without operands and place. Then each field of the program has one line per entry. A value is a number,
`true`, `false`, `none`, a string in which `"`, `\\` and both ends of a line have a `\\`, a reference to a table, or one
of these with values inside: `(sequence)`, `{set}` in the order of its written entries, `[key value]` in the order of
the program, `Name(field value)`.
"""
from dataclasses import fields
from pathlib import Path
import re

from .codegen import Layout
from .frontend import shown
from .ir import Access, Batch, Function, Mesh, Op, Program, Site, Type

MARKS = {Type: "$", Site: "@", Op: "%"}
RECORDS = Function, Mesh, Batch, Access
FIELDS = {kind: [f.name for f in fields(kind)] for kind in (*MARKS, *RECORDS)}
LISTS = {kind: [f.name for f in fields(kind) if f.default_factory is list] for kind in RECORDS}
ENTRIES = "typed", "logical", "plan"  # A compiler can continue from these texts.
ENDS = {"n": "\n", "r": "\r"}
WORDS = {"none": None, "true": True, "false": False}
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\w*[(\[{]|[)\]}]|[^\s()\[\]{}"]+')


def quoted(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r") + '"'


def key(node):
    """Nothing tells equal nodes without operands and place apart, such as the constants of a pass."""
    return id(node) if node.args or node.body or node.site else node


class Writer:
    def __init__(self):
        self.tables = {kind: [] for kind in MARKS}
        self.known = {}  # A type, a place or the key of a node -> its number.

    def number(self, name, value):
        if name not in self.known:
            kind = type(value)
            line = " ".join(self.text(getattr(value, field)) for field in FIELDS[kind])
            table = self.tables[kind]
            self.known[name] = f"{MARKS[kind]}{len(table)}"
            table.append(f"{self.known[name]} {line}")
        return self.known[name]

    def node(self, root):
        """A long expression must not need a deep stack."""
        stack = [root]
        while stack:
            node = stack[-1]
            if missing := [n for n in (*node.args, *node.body) if key(n) not in self.known]:
                stack += reversed(missing)
            else:
                self.number(key(node), stack.pop())
        return self.known[key(root)]

    def text(self, value):
        match value:
            case None | bool():
                return str(value).lower()
            case int():
                return str(value)
            case str():
                return quoted(value)
            case Path():
                return quoted(value.as_posix())
            case Op():
                return self.node(value)
            case Type() | Site():
                return self.number(value, value)
            case tuple() | list():
                return f"({' '.join(map(self.text, value))})"
            case set() | frozenset():
                return f"{{{' '.join(sorted(map(self.text, value)))}}}"
            case dict():
                return f"[{' '.join(self.text(x) for entry in value.items() for x in entry)}]"
        kind = type(value)
        return f"{kind.__name__}({' '.join(f'{n} {self.text(getattr(value, n))}' for n in FIELDS[kind])})"


def write(program):
    writer, lines = Writer(), []
    for name in (f.name for f in fields(Program) if f.name != "layout"):
        value = getattr(program, name)
        if isinstance(value, dict):
            entries = (f"{writer.text(k)} {writer.text(v)}" for k, v in value.items())
        elif isinstance(value, (list, tuple)):
            entries = map(writer.text, value)
        else:
            entries = sorted(map(writer.text, value)) if isinstance(value, set) else [writer.text(value)]
        lines += (f"{name} {entry}" for entry in entries)
    return "\n".join([*(line for table in writer.tables.values() for line in table), *lines, ""])


def show(place, program):
    """The text of a program at one of the places of the compiler. Before `typed` that is a parser."""
    if place == "tokens":
        return "".join(f"{quoted(token)} {quoted(shown(path, program.folder))} {line} {column}\n"
                       for token, (path, line, column, _) in program.tokens)
    return write(program.program(True, {}) if place == "parse" else program)


def values(tokens, known):
    """The values up to the next closing bracket or the end of the line."""
    for token in tokens:
        if token[0] == '"':
            yield re.sub(r"\\(.)", lambda m: ENDS.get(m[1], m[1]), token[1:-1])
        elif token in known:
            yield known[token]
        elif token in ")]}":
            return
        elif token[-1] in "([{":
            inside = values(tokens, known)
            if token == "(":
                yield tuple(inside)
            elif token == "{":
                yield set(inside)
            else:
                table = dict(zip(inside, inside))
                yield table if token == "[" else record(token[:-1], table)
        else:
            yield int(token) if token.lstrip("-").isdigit() else token


def record(name, table):
    kind = next(kind for kind in RECORDS if kind.__name__ == name)
    return kind(**table | {n: list(table[n]) for n in LISTS[kind]})


def read(text):
    known, kinds = dict(WORDS), {mark: kind for kind, mark in MARKS.items()}
    program = Program({}, {}, {})
    for line in text.split("\n")[:-1]:
        name, _, rest = line.partition(" ")
        entry = tuple(values(iter(TOKEN.findall(rest)), known))
        if name[0] in kinds:
            known[name] = kinds[name[0]](*entry)
            continue
        table = getattr(program, name)
        if isinstance(table, dict):
            table.update([entry])
        elif isinstance(table, set):
            table.update(entry)
        elif isinstance(table, (list, tuple)):
            setattr(program, name, table + type(table)(entry))
        else:
            setattr(program, name, *entry)
    program.files = set(map(Path, program.files))
    if program.target:
        program.layout = Layout(program)
    return program
