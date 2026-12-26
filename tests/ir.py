"""Read a program that `vg emit --after` wrote. compiler/text.hpp describes the format."""
from collections import defaultdict
from dataclasses import dataclass, field
import re
from types import SimpleNamespace

ENDS = {"n": "\n", "r": "\r"}
WORDS = {"none": None, "true": True, "false": False}
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\w*[(\[{]|[)\]}]|[^\s()\[\]{}"]+')
SINGLE = "merge", "fault", "target"
LISTS = "plan", "startup", "sites", "exports", "files", "lengths", "count_only"


@dataclass(frozen=True)
class Type:
    name: str
    element: "Type | None" = None
    rank: int = 1

    def __str__(self):
        rank = f",{self.rank}" if self.rank > 1 and self.name == "Array" else ""
        return f"{self.name}<{self.element}{rank}>" if self.element and self.name != "Depth" else self.name


I32, F32, VEC4 = map(Type, ("i32", "f32", "vec4"))
DEPTH, COLOR = Type("Depth", F32, 2), Type("Image", VEC4, 2)


@dataclass(frozen=True)
class Site:
    file: str
    line: int
    column: int
    text: str
    function: str
    expanded: tuple
    inside: str


@dataclass(frozen=True)
class Op:
    op: str
    type: Type
    args: tuple
    name: str
    body: tuple
    site: Site | None = field(compare=False, repr=False)

    def walk(self):
        yield self
        for child in self.args + self.body:
            yield from child.walk()


class Program:
    def __init__(self, text):
        known, kinds, fields = dict(WORDS), {"$": Type, "@": Site, "%": Op}, defaultdict(list)
        for line in text.split("\n")[:-1]:
            name, _, rest = line.partition(" ")
            entry = tuple(values(iter(TOKEN.findall(rest)), known))
            if name[0] in kinds:
                known[name] = kinds[name[0]](*entry)
            else:
                fields[name].append(entry)
        self.__dict__ |= {name: entries[0][0] for name, entries in fields.items() if name in SINGLE}
        self.__dict__ |= {name: [entry[0] for entry in fields.pop(name, ())] for name in LISTS}
        self.fields = fields

    def __getattr__(self, name):
        """Returns a table by its name. A table that the text does not mention is empty."""
        return dict(self.fields[name]) if name[0] != "_" else object.__getattribute__(self, name)

    def effects(self, loop):
        """How this loop of a batch uses arrays, images and variables."""
        return next(access.uses for batch in self.plan for other, access in zip(batch.loops, batch.accesses)
                    if other == loop)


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
                yield table if token == "[" else SimpleNamespace(**table)
        else:
            yield int(token) if token.lstrip("-").isdigit() else token
