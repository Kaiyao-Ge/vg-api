"""Parse VG into a single typed program for the CPU and GPU."""
from copy import copy
from dataclasses import replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

from .ir import (BOOL, COLOR, DEPTH, F32, I32, MAT4, NUMERIC, STRING, VEC2, VEC3, VEC4, VOID, Function, Mesh, Site,
                 Op, Program, Type, attachments, branches, diagnostic, endings, ends, inspect, legacy_targets, limited,
                 resource_name, temporary, updates)
from .streams import STREAM_OPS, ZERO, element, lower_streams, overwritten, rename, single, stream, substitute
from .domains import infer_lengths, inline_scalars
from .targets import specialize
from .access import check_access
from .instructions import instruction
from .layout import constant, varying
from .shapes import axes, shape
from .versions import Call, bind_values, borrow_error, check_borrows, check_recursion, location, share_values
from .values import inline_calls, order_values
from .vgtypes import CPU, FORMATS, IVEC2, REPLACED, SAMPLES, WIDTH, constructor, member, filled, surface, whole

NUMBER = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[fF]?", re.A)
TOKEN = re.compile(r'"(?:[^"\\\n]|\\[^\n])*"|' r'(//[^\n]*|/\*.*?\*/|\s+)|("[^\n]*)|(/\*)|[a-zA-Z_]\w*|'
                   + NUMBER.pattern + r"|"
                   r"\+\+|--|&&|\|\||<<|>>|[-+*/%<>=!]=|.", re.A | re.S)
PREC = {"||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, "<=": 7, ">": 7, ">=": 7,
        "<<": 8, ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10}
NESTING = 200  # Statements, operands and ?: around anything.
INTEGER = {"%", "&", "|", "^", "<<", ">>"}
LIB = Path(__file__).resolve().parents[1] / "lib"
PRELUDE = LIB / "prelude.vg"
AUTO = Type("auto")
SAMPLED = Type("sampled")
# The height and width of undeclared images, as in runtime/device.hpp.
FIXED = {"color": (1080, 1440), "camera-depth": (1080, 1440), "depth": (2048, 2048)}
STORED = {"color": "Surface::Color", "camera-depth": "Surface::Depth", "depth": "Surface::Depth32"}
HOSTED = "vgHost_"
# A call of one of these always means the language's own function.
RESERVED = {"print", "clear", "present", "target", "depthOnly", "ivec2", *CPU, *NUMERIC}
# These functions of the library are for the compiler.
PRIVATE = {"vgCompact", "vgCount", "vgEmpty", "vgSum", "vgScan", "vgScatterOne"}
TRUE, FALSE = (Op("literal", BOOL, name=name) for name in ("true", "false"))


@limited
def analyze(source, *, source_path=None, exports=(), library=None, fuse=True, reference=False):
    return Parser(source, library, source_path).program(fuse, exports, reference)


def parse(source, *, target="vulkan", reference=False, **options):
    return specialize(analyze(source, reference=reference, **options), target, reference)


@lru_cache(32)
def tokenize(source, file):
    return tuple(words(source, file))


def words(source, file):
    # Some editors start a UTF-8 file with a byte order mark.
    source = source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    line = 1
    lines = source.split("\n")
    for match in TOKEN.finditer(source):
        token = match.group()
        if not match[1]:
            loc = line, match.start() - source.rfind("\n", 0, match.start()), lines[line-1]
            problem = ("Expected a UTF-8 string without NUL" if match[2] else "This comment has no end" if match[3] else
                       f"Only comments and strings can contain {token} (U+{ord(token):04X})" if token[0] > "~" else "")
            if problem:
                raise ValueError(diagnostic("E0101", problem, Site(file, *loc)))
            yield token, loc
        line += token.count("\n")
    yield "", (line, len(lines[-1])+1, lines[-1])


def read(path):
    try:
        return path.read_text(encoding="utf8")
    except UnicodeError:
        raise ValueError(diagnostic("E0101", f"{path.name} is not UTF-8", None)) from None


def module_tokens(path, source, folder, files, active=()):
    """Resolve a module's leading imports once, relative to the declaring file."""
    def fail(message, loc):
        raise ValueError(diagnostic("E0101", message, Site(shown(path, folder), *loc)))

    files.add(path)
    tokens = iter(tokenize(source, shown(path, folder)))
    token, loc = next(tokens)
    while token == "import":
        file = next(tokens)[0]
        if not file.startswith('"') or len(file) < 3 or next(tokens)[0] != ";":
            fail('Expected import "path.vg";', loc)
        try:
            child = (path.parent / file[1:-1]).resolve()
            code = "" if child in files else child.read_text(encoding="utf8")
        except UnicodeError:
            fail(f"{file[1:-1]} is not UTF-8", loc)
        except (OSError, RuntimeError, ValueError):  # A loop of links, or a path that no file can have.
            fail(f"Cannot read {file[1:-1]}", loc)
        if child == path or child in active:
            fail(f"Cyclic import of {shown(child, folder)}", loc)
        if child not in files:
            yield from module_tokens(child, code, folder, files, (*active, path))
        token, loc = next(tokens)
    while token:
        yield token, (path, *loc)
        token, loc = next(tokens)
    if not active:
        yield "", (path, *loc)


@lru_cache
def shipped(path):
    return path.parent == LIB


@lru_cache
def shown(path, folder):
    """The name of a file in messages and programs. It tells nothing about the folders of the user."""
    if shipped(path):
        return "vg/lib/" + path.name
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # It is on another drive.
        return path.as_posix()


def structs(tokens):
    """The names of the records that these tokens declare."""
    return {name for (word, _), (name, _) in zip(tokens, tokens[1:]) if word == "struct"}


def skips(body):
    """Does a continue of the enclosing loop occur here?"""
    return any(s.op == "continue" or s.op in ("if", "else") and skips(s.body) for s in body)


def located(parse):
    def parse_at(self, *args, **kwargs):
        site = self.site()
        result = parse(self, *args, **kwargs)
        if isinstance(result, Op) and not result.site:
            return replace(result, site=site)
        return result
    return parse_at


def nested(parse):
    def parse_inside(self, *args, **kwargs):
        if self.depth > NESTING:
            self.fail(f"Nested deeper than {NESTING} levels")
        self.depth += 1
        result = parse(self, *args, **kwargs)
        self.depth -= 1
        return result
    return parse_inside


def scalar_step(dst, value):
    """Write one number between the loops of a GPU function."""
    return single(Op("store", args=(dst, ZERO, value)) if dst.type.array else Op("assign", args=(dst, value)), name="scalar")


class Launch(Exception):
    """The function on trial needs a launch of its own."""


class Undecided(Exception):
    """The function on trial calls one whose own trial comes first."""


class Parser:
    def __init__(self, source, library, source_path):
        self.root = Path(source_path or "<source>").resolve()
        self.folder = self.root.parent
        self.files = set()
        if library is None:
            library = PRELUDE.read_text(encoding="utf8")
        library = list(module_tokens(PRELUDE, library, self.folder, self.files))[:-1]
        program = list(module_tokens(self.root, source, self.folder, self.files))
        self.tokens = library + program
        self.expanding = set()
        self.context = ()
        self.callers = ()  # The calls that asked for the function being parsed.
        self.entry = None  # The call of the program that led into the library.
        self.entries = {}  # That call for each function that exists because of it.
        self.copies = {}
        self.origins = {}  # The function in the source of each copy, and the functions among its arguments.
        self.functions = {}
        self.overloads = {}, {}  # The functions of the program, then of the library, by the name in the source.
        self.titles = {}  # That name for every function that needed another one here.
        self.function = ""
        self.instructions = set()  # Those that the program calls.
        self.constant = True  # Outside functions every expression is one.
        self.reserved = {token for token, _ in self.tokens}
        self.library_records = structs(library)
        # The program keeps its names. A record of the library steps aside.
        aside = {name: temporary(self.reserved, {}, name, None, VOID).name
                 for name in self.library_records & structs(program)}
        if aside:
            self.tokens = [(aside.get(t, t) if shipped(loc[0]) else t, loc) for t, loc in self.tokens]
        self.hosted_prefix = HOSTED
        while any(token.startswith(self.hosted_prefix) for token in self.reserved):
            self.hosted_prefix += "_"
        self.pos = 0
        self.depth = 0  # What encloses this place in its function, see NESTING.
        self.arrays = {}
        self.shapes, self.formats = {}, {}
        self.array_sites = {}
        self.places = {}  # The line of each global name.
        self.names = {}
        self.declared = set()  # The temporaries of GPU entries that have a length of their own.
        self.values = {}
        self.globals = {}  # Until the first function these are the constants.
        self.shared = {}  # The constants of the library.
        self.records, self.meshes, self.images = {}, {}, {}
        self.clears = []
        self.signatures = {}
        self.work = []
        self.writable = {}
        self.state = {}
        self.body_uses = {}  # The uses of each function body, see versions.Call.
        self.uses = []  # Those of the body being parsed.
        self.externals = {}
        self.reads = []  # Functions in stream arguments, with what changes before their last call.
        self.launches = {}  # See launched.
        self.trial = False
        self.result = VOID
        self.region_call = None  # Where a call stands alone in a GPU entry.
        self.stage = "cpu"
        self.fragment = None
        self.readonly = set()
        self.outputs = ()
        self.looping = False

    @property
    def token(self):
        return self.tokens[self.pos][0]

    def site(self, pos=None):
        path, line, column, text = self.tokens[self.pos if pos is None else pos][1]
        site = Site(shown(path, self.folder), line, column, text, self.title(self.function), self.context)
        # A library is not at fault for what it was given.
        return replace(self.entry, inside=site.label()) if self.entry else site

    def title(self, function):
        return self.titles.get(function, function)

    def fail(self, message, pos=None, *, site=None):
        site = site or self.site(pos)
        site = replace(site, expanded=self.callers + site.expanded)
        raise ValueError(diagnostic("E0101", message, site))

    def accept(self, token):
        if self.token != token:
            return False
        self.pos += 1
        return True

    def word(self, token):
        """Accept a word that is special only as long as no variable has its name."""
        return token not in self.vars and self.accept(token)

    def take(self, expected=None):
        token = self.token
        if not token or (expected and token != expected):
            self.fail(f"Expected {expected or 'token'}, got {token or 'end of source'}")
        self.pos += 1
        return token

    def identifier(self):
        if not re.fullmatch(r"[A-Za-z_]\w*", self.token):
            self.fail(f"Expected identifier, got {self.token}")
        return self.take()

    def kind(self, stage=None, formats=False):
        self.format = ""
        if stage == "cpu" and self.accept("string"):
            return STRING
        if self.accept("Depth"):
            return DEPTH
        container = self.take() if self.token in ("Array", "Mesh", "Image", "Images") else None
        if container:
            self.take("<")
        name = self.identifier()
        if name in self.state and (container or stage != "cpu"):
            self.fail("Records containing arrays require CPU scope")
        if container == "Images" and name == "Depth":
            self.fail("There are no lists of depth images, use Images<float>")
        if name not in NUMERIC and name not in self.records and name != "mat4":
            self.fail(f"Unknown type {name}")
        rank = {"Image": 2, "Images": 3}.get(container, 1)
        image = container in ("Image", "Images")
        if container == "Array" and self.accept(","):
            if self.token not in ("1", "2", "3"):
                self.fail("An Array has 1 to 3 dimensions")
            rank = int(self.take())
        if image and formats and self.accept(","):
            self.format = self.take()
        if container:
            self.take(">")
        kind = NUMERIC.get(name, Type(name))
        if image and kind not in (F32, VEC2, VEC4):
            self.fail(f"An {container} holds float, vec2 or vec4")
        if self.format not in FORMATS or self.format == "srgb8" and kind != VEC4:
            self.fail(f"Cannot store {kind} as {self.format}")
        if container == "Mesh" and name not in self.records:
            self.fail("Expected a vertex struct")
        return Type(container, kind, rank) if container else kind

    def declaration(self, function=False):
        name = self.identifier()
        if function and name == "operator" and self.token in ("+", "-", "*", "/"):
            return name + self.take()
        own = self.records.keys() - self.library_records
        if (any(name in table for table in (self.arrays, self.values, self.scope(), own, self.meshes))
                or not function and name in self.overloads[self.library()]):
            self.fail(f"Duplicate declaration {name}")
        path, line, *_ = self.tokens[self.pos - 1][1]
        self.places[name] = f"{shown(path, self.folder)}:{line}"
        if name in self.signatures and self.library(self.signatures[name][3]) and not self.library():
            # The program keeps its names. A function of the library steps aside.
            new = self.separate(name)
            for table in (self.signatures, self.writable, self.externals):
                if name in table:
                    table[new] = table.pop(name)
            family = self.overloads[True][name]
            family[family.index(name)] = new
        return name

    def fresh(self, name):
        """A new variable cannot hide another one."""
        if name in self.vars:
            hidden = self.vars[name] is self.scope().get(name)
            self.fail(f"Duplicate variable {name}" + (f", see {self.places[name]}" if hidden else ""))

    def library(self, pos=None):
        return shipped(self.tokens[self.pos if pos is None else pos][1][0])

    def scope(self):
        """The global names that this file can read. A library knows none of the program."""
        return self.shared if self.library() else self.globals

    def separate(self, name):
        """Another name for a function that shares its own."""
        new = self.temporary(name.rstrip("+-*/"), None).name
        self.titles[new] = name
        return new

    def overload(self, name, stage, params, single):
        """Functions with one name differ in the types of their parameters. Only the first keeps the name here."""
        family = self.overloads[self.library()].setdefault(name, [])
        for other in family:
            its_stage, its_params, *_ = self.signatures[other]
            if (single or its_stage != stage or stage == "cpu" and other in self.externals
                    or [p.type for p in its_params] == [p.type for p in params]):
                self.fail(f"Duplicate declaration {name}, see {self.described(other)}")
        family.append(self.separate(name) if family or not name.isidentifier() else name)
        return family[-1]

    def described(self, function):
        _, params, _, start = self.signatures[function]
        path, line, *_ = self.tokens[start - 1][1]
        return f"{self.title(function)}({', '.join(str(p.type) for p in params)}) at {shown(path, self.folder)}:{line}"

    def record(self):
        name = self.declaration()
        if name in NUMERIC or name in ("Array", "Mesh", "Image", "Images", "Depth", "auto", "mat4", "i32", "f32",
                                      "void", "bool", "ivec2", "string"):
            self.fail(f"Duplicate type {name}")
        self.take("{")
        fields = {}
        while not self.accept("}"):
            if self.token not in NUMERIC and self.token not in ("Array", "mat4"):
                self.fail(f"Unsupported field type {self.token}")
            kind = self.kind()
            field = self.identifier()
            if field in fields:
                self.fail(f"Duplicate field {field}")
            fields[field] = kind
            self.take(";")
        self.take(";")
        if not fields:
            self.fail("Empty struct")
        self.records[name] = fields
        if any(t.array for t in fields.values()):
            self.state[name] = fields

    def mesh(self):
        self.take("<")
        vertex = self.kind()
        if vertex.name not in self.records:
            self.fail(f"Expected a vertex struct, got {vertex}")
        self.take(">")
        name = self.declaration()
        self.take("=")
        if self.accept("load"):
            self.take("(")
            path = self.take()
            if not path.startswith('"') or len(path) < 3:
                self.fail("Expected a mesh path")
            self.take(")")
            file = Path(path[1:-1])
            owner = self.tokens[self.pos - 2][1][0]
            if owner != self.root:
                file = owner.parent / file
            mesh = Mesh(vertex, path=str(file))
        else:
            self.take("{")
            vertices = []
            while self.token != "}":
                vertices.append(self.static(vertex, f"vertex {len(vertices)} of {name}"))
                if not self.accept(","):
                    break
            self.take("}")
            if not vertices or len(vertices) % 3:
                self.fail(f"Mesh {name} requires complete triangles")
            mesh = Mesh(vertex, tuple(vertices))
        self.take(";")
        self.meshes[name] = mesh

    def allocation(self, kind, name):
        if not self.accept("("):
            self.fail(f"{name} requires an initializer")
        start, form = self.pos, self.format
        if kind.image:
            shadow = kind == DEPTH and self.word("shadowSize")
            if shadow or self.word("size"):
                self.take(",")
            initial = self.expr()
            if initial.type != I32 or kind == DEPTH and self.token != ",":
                if form or kind not in (DEPTH, COLOR):
                    self.fail(f"{name} requires two lengths")
                initial = self.convert(initial, kind.element)
                if self.constant:
                    initial = self.settled(initial, f"initializer for {name}")
                self.take(")")
                role = "depth" if shadow else "camera-depth" if kind == DEPTH else "color"
                shape = (Op("literal", I32, name=str(n)) for n in FIXED[role])
                return Op("allocate", kind, (*shape, Op("builtin_var", name=STORED[role]), initial), name)
            self.pos = start
        first, sizes = self.site(), []
        while len(sizes) < kind.rank:
            if sizes:
                self.take(",")
            site = self.site()
            size = self.expr()
            if self.constant or not any(varying(size, self.records)):
                size = self.settled(size, f"array length for {name}")
            sizes.append(size)
            known = [int(s.name) for s in sizes if s.op == "literal" and s.type == I32]
            if size.type != I32 or min(known, default=1) <= 0 or math.prod(known) >= 2**31:
                self.fail(f"Invalid array length for {name}", site=site)
        self.take(")")
        if kind.image:
            sizes.append(Op("builtin_var", name=surface(kind, form)))
        return Op("allocate", kind, tuple(sizes), name, site=first)

    def program(self, fuse, exports, reference):
        # Collect signatures before checking bodies so CPU code can call later definitions.
        setup = []
        while self.token and self.token != "parallel":
            self.vars = self.scope()
            if self.accept("struct"):
                self.record()
                continue
            if self.accept("Mesh"):
                self.mesh()
                continue
            if self.token in ("Array", "Image", "Images", "Depth"):
                kind = self.kind(formats=True)
                name = self.declaration()
                self.array_sites[name] = self.site(self.pos - 1)
                if self.accept("="):
                    values = self.elements(kind)
                    if any(n.op == "call" for v in values for n in v.walk()):
                        self.fail(f"The elements of {name} can only call GPU functions that consist of one return")
                    self.take(";")
                    self.arrays[name] = kind, len(values)
                    setup += self.fill(Op("var", kind, name=name), values)
                    continue
                if kind.rank == 1 and self.accept(";"):
                    self.arrays[name] = (kind, None)  # Infer capacity from the defining stream.
                    continue
                args = self.allocation(kind, name).args
                self.take(";")
                sizes, rest = tuple(int(n.name) for n in args[:kind.rank]), args[kind.rank:]
                self.arrays[name] = kind, math.prod(sizes)
                if kind.rank > 1:
                    self.shapes[name] = sizes
                if kind.image:
                    self.formats[name] = rest[0].name
                    self.clears += (Op("clear", args=(Op("var", kind, name=name), color)) for color in rest[1:])
                continue
            if self.accept("const"):  # Only a name: every use reads as the value itself.
                kind = self.kind()
                name = self.declaration()
                self.take("=")
                self.vars[name] = self.static(kind, name)
                self.take(";")
                continue
            if self.token not in ("cpu", "gpu", "extern"):
                kind = self.kind()
                name = self.declaration()
                self.values[name] = self.static(kind, name) if self.accept("=") else filled(kind, self.records)
                self.take(";")
                continue
            external = self.accept("extern")
            stage = self.take("cpu" if external and not self.library() else None)
            modes = []
            if stage == "gpu" and self.accept("auto"):
                result = AUTO
            elif not external and self.accept("bool"):
                result = BOOL
            else:
                result = VOID if self.accept("void") else self.kind(stage)
            name = self.declaration(function=True)
            self.take("(")
            params = {}
            writable = set()
            while self.token != ")":
                mode = ""
                if external and self.token in ("in", "out", "inout"):
                    mode = {"in": "read", "out": "write", "inout": "read_write"}[self.take()]
                kind = AUTO if stage == "gpu" and result in (AUTO, VOID) and self.accept("auto") else self.kind(stage)
                if external:
                    if kind.array != bool(mode):
                        self.fail("Only extern array parameters require in, out or inout")
                    supported = stage == "gpu" or (
                        kind.element in (I32, F32) if kind.name == "Array" else kind in (I32, F32, STRING))
                    if not supported:
                        self.fail(f"Unsupported extern parameter {kind}")
                    modes.append(mode)
                if stage == "gpu" and result != VOID and kind.name == "Mesh":
                    self.fail("Storage arguments require a GPU entry function")
                borrow = self.accept("&")
                param = self.identifier()
                if borrow:
                    if external or not (kind.value or kind.name in self.state or kind == AUTO):
                        borrow_error("Expected an array, mesh or CPU state parameter", self.site(self.pos-1))
                    writable.add(param)
                if param in params:
                    self.fail(f"Duplicate parameter {param}")
                params[param] = Op("mesh" if kind.name == "Mesh" else "var", kind, name=param)
                if not self.accept(","):
                    break
            self.take(")")
            if not name.isidentifier() and (
                    stage == "cpu" or len(params) != 2 and (len(params) != 1 or name != "operator-")
                    or not any(self.composite(p.type) for p in params.values())):
                self.fail(f"{name} expects a GPU function of two operands, at least one of them a struct or a mat4")
            if not self.library() and (name in RESERVED or external and name == "main"):
                self.fail(f"Reserved function name {name}")
            name = self.overload(name, stage, params.values(), external and stage == "cpu" or name == "main")
            self.writable[name] = frozenset(writable)
            if external:
                if stage == "gpu" and not instruction(Op("builtin", result, tuple(params.values()), self.title(name))):
                    self.fail(f"Unknown instruction {self.title(name)}")
                if stage == "cpu" and result not in (VOID, I32, F32, STRING):
                    self.fail(f"Unsupported extern result {result}")
                self.externals[name] = tuple(modes)
                self.signatures[name] = (stage, tuple(params.values()), result, self.pos)
                self.take(";")
                continue
            if stage == "gpu" and result.resource and result.name != "Array":
                self.fail("Only CPU functions return image or mesh storage")
            self.take("{")
            self.signatures[name] = (stage, tuple(params.values()), result, self.pos)
            level = 1
            while level:
                token = self.take()
                level += (token == "{") - (token == "}")
        public = {}
        if exports:
            for name in exports:
                if len(same := self.overloads[False].get(name, ())) > 1:
                    self.fail(f"An export needs a name of its own, there is {', '.join(map(self.described, same))}")
                if (not same or name in self.externals
                        or name in ("main", "print", "array", "values", "nextFrame", "Module", "invoke", "Call")):
                    self.fail(f"Invalid export {name}")
                stage, params, result, start = self.signatures[name]
                if (result not in (VOID, I32, F32)
                        or (stage == "gpu" and result != VOID)
                        or any(p.type not in (I32, F32) and not
                               (p.type.array and p.type.rank == 1 and p.type.element in (I32, F32)) for p in params)):
                    self.fail(f"Unsupported export signature for {name}", start - 1)
                path, line, *_ = self.tokens[start - 1][1]
                public[name] = f"{path.name}:{line}"
            if self.token:
                self.fail("A module cannot contain top-level loops")
        elif self.token == "parallel":
            if any(not self.library(start) and (s == "cpu" or t == VOID and not any(p.type == AUTO for p in params))
                   for s, params, t, start in self.signatures.values()):
                self.fail("Cannot mix top-level loops with function entries")
            self.signatures[""] = ("gpu", (), VOID, self.pos)
        elif "main" not in self.signatures or self.signatures["main"][:3] != ("cpu", (), VOID):
            self.fail("Expected cpu void main()")

        self.globals |= {n: Op("var", kind, name=n) for n, (kind, _) in self.arrays.items()}
        self.globals.update((n, Op("global", v.type, name=n)) for n, v in self.values.items())
        self.constant = False
        functions = self.functions
        self.work = [name for name, (*_, start) in self.signatures.items() if not self.library(start)]
        for name in self.work:
            stage, params, result, start = self.signatures[name]
            if name in self.externals:
                if stage == "cpu":
                    functions[name] = Function(stage, params, (), result, self.externals[name],
                                               provided=self.title(name) * self.library(start))
                continue
            if result == AUTO or any(p.type == AUTO for p in params):
                continue  # Specialize generic helpers at the call site.
            launched = self.launched(name)
            params, writable = self.enter(name)
            if launched:
                functions.update(self.result_entry(name, params, result, writable))
                continue
            functions[name] = self.definition(name, params, writable)
        self.function, self.entry, self.pos = "", None, len(self.tokens) - 1  # What is missing now is missing at the end.
        if setup and not public and "main" in functions:
            functions["main"] = replace(functions["main"], body=(*setup, *functions["main"].body))
            setup = []
        check_recursion(self)
        check_borrows(self, functions)
        inline_calls(functions, self.state)
        # Sequence arguments while a CPU record is still one operand.
        order_values(functions, self.temporary, self.state)
        bind_values(self, functions)
        for state in self.state:
            del self.records[state]
        # Keep main and self-contained kernels (their assignments can size
        # global arrays). Expanded regions need only the caller's scratch.
        reached, used = set(), set(self.globals)
        stack = list(public) or [n for n, f in functions.items() if n == "main" or (f.entry and not f.params)]
        while stack:
            name = stack.pop()
            if name in reached:
                continue
            reached.add(name)
            for stmt in functions[name].body:
                for op in stmt.walk():
                    if op.op == "call" and op.name in functions:
                        stack.append(op.name)
                    if op.op == "var" and op.type.array:
                        used.add(op.name)
        program = Program(self.arrays, self.values, functions, self.records, self.meshes, self.images,
                          merge=fuse, source=functions.copy(),
                          exports=public, files=self.files, shapes=self.shapes, formats=self.formats, names=self.names,
                          reserved=self.reserved,
                          startup=tuple(s for s in (*self.clears, *setup) if s.args[0].name in used))
        infer_lengths(program, self.declared, self.array_sites, reached, used, self.globals)
        program.functions, program.source = ({n: f for n, f in table.items() if n in reached}
                                             for table in (program.functions, program.source))
        self.arrays = program.arrays = {n: info for n, info in self.arrays.items() if n in used}
        inline_scalars(program)
        check_access(program, reference)
        self.functions = {}  # Lowering a filter can ask for further copies.
        counts = lower_streams(program, fuse, self.compact)
        program.functions |= self.functions
        program.count_only = {n.name for n in counts}
        # Specialize the VG library once. No target needs a parser to instantiate it.
        for fn in program.functions.values():
            for loop in fn.body:
                if (loop.op in ("scan", "reduce") and loop.name == "sum"
                        and loop.body[-1].args[-1].type == I32 and loop.op not in program.sequential):
                    src, dst = (Op("var", Type("Array", I32), name=n) for n in ("@items", "@out"))
                    self.stage, self.result = "gpu", VOID
                    region, = self.standard("vgScan" if loop.op == "scan" else "vgSum", (src, dst), loop.site)
                    program.sequential[loop.op] = src, dst, region
        share_values(program)
        self.check_images(program)
        if any(not i.cpu for i in self.instructions):
            self.check_derivatives(program)
        return program

    def enter(self, name):
        """Start the body of a function in a scope of its own."""
        self.stage, params, self.result, self.pos = self.signatures[name]
        self.function, functions = self.origins.get(name, (name, {}))
        self.uses = self.body_uses.setdefault(name, [])
        self.constant, self.entry, self.depth = False, self.entries.get(name), 0
        self.vars = self.scope().copy()
        # A helper expanded in this body still means the global that a parameter hides.
        own = {p.name: self.temporary(p.name, None, p.type).name if p.name in self.globals or p.name in self.meshes
               else p.name for p in params}
        params = tuple(replace(p, name=own[p.name]) for p in params)
        writable = frozenset(own[n] for n in self.writable.get(name, ()))
        self.vars.update(zip(own, params), **functions)
        self.readonly = {n for n, v in self.vars.items() if not v.type.array}
        self.fragment = None
        return params, writable

    def definition(self, name, params, writable):
        if self.stage == "gpu" and self.result == VOID:
            body = list(self.gpu_body(name))
            if not body:
                self.fail("Expected parallel for")
        else:
            body = []
            while not self.accept("}"):
                body.append(self.statement())
        if self.result != VOID and not ends(body, "return"):
            self.fail(f"Missing return from {name}")
        return Function(self.stage, params, tuple(legacy_targets(body)), self.result, writable=writable)

    def launched(self, name):
        """Is this function with a result a launch of its own? All others are evaluated wherever they are called.

        Only the types tell which functions its body calls, so a copy of the parser tries to read it as one value.
        """
        stage, _, result, _ = self.signatures[name]
        if stage == "cpu" or self.constant or name in self.externals or result in (VOID, AUTO):
            return False
        if self.trial and name not in self.launches:
            raise Undecided(name)
        waiting = [] if name in self.launches else [name]
        while waiting:  # Trials do not nest, so a chain of calls can be long.
            try:
                self.launches[waiting[-1]] = self.tried(waiting[-1])
                waiting.pop()
            except Undecided as callee:
                if callee.args[0] in waiting:
                    self.launches[callee.args[0]] = False  # A recursion, which is an error anyway.
                else:
                    waiting += callee.args
        return self.launches[name]

    def tried(self, name):
        """Does the body of this function need a launch?"""
        *_, result, start = self.signatures[name]
        own = {k: v.copy() for k, v in vars(self).items() if type(v) in (dict, list, set) and k != "launches"}
        trial = copy(self)
        vars(trial).update(own, trial=True, context=(), callers=(), expanding=set(), looping=False)
        try:
            if not result.array:
                trial.definition(name, *trial.enter(name))
        except Launch:
            if result not in (I32, F32):
                self.fail("Expected an array or scalar GPU result", start - 1)
            return True
        return bool(result.array)

    def needs_launch(self):
        if self.trial:
            raise Launch

    def check_images(self, program):
        entries = [fn for fn in program.functions.values() if fn.entry]
        for fn in program.functions.values():
            for stmt in fn.body:
                for node in stmt.walk():
                    if node.op not in ("sample", "call"):
                        continue
                    for arg in node.args:
                        if arg.op != "image":
                            continue
                        role = self.images.get(arg.name)
                        if not role:
                            self.fail(f"{arg.name} read before first write", site=node.site or stmt.site)
                        if (role == "camera-depth" or (arg.type == DEPTH and role != "depth")
                                or (arg.type == COLOR and role != "color")):
                            self.fail(f"cannot use {arg.name} as input to {node.name}", site=node.site or stmt.site)
        written = set()
        for fn in entries:
            written.clear()
            for loop in fn.body:
                access = inspect(loop, program.functions)
                if loop.op != "coverage":
                    for n in loop.walk():
                        if n.op == "instance":
                            self.fail("instance requires a vertex expression", site=n.site or loop.site)
                targets = {arg.name for arg, use in zip(attachments(loop), loop.args[3:]) if use.op != "in"}
                for resource, site in access.pixels.items():
                    site = site or loop.site
                    if resource in targets:
                        self.fail(f"The draw reads its own target {resource}. Pass the image a second time, "
                                  "to a parameter without &", site=site)
                    elif resource in self.images and len(entries) == 1 and resource not in written:
                        self.fail(f"{resource} read before first write", site=site)
                written.update(targets)
        if (self.images or "" in program.functions) and "color" not in self.images.values() and not any(
                t.type != DEPTH for fn in entries for s in fn.body for t in attachments(s)):
            self.fail("Expected a target(color, depth) for output")

    def check_derivatives(self, program):
        """Only a fragment has neighbours. Find the calls elsewhere that reach such an instruction."""
        found = set()

        def reaches(node):
            return node.name in found if node.op == "call" else node.op == "builtin" and (
                entry := instruction(node)) and not entry.cpu

        while new := {name for name, fn in program.functions.items() if name not in found and not fn.entry
                      and any(reaches(n) for s in fn.body for n in s.walk())}:
            found |= new
        for fn in program.functions.values():
            for s in fn.body if fn.entry or fn.stage == "cpu" else ():
                for n in filter(reaches, (s.args[2] if s.op == "coverage" else s).walk()):
                    self.fail(f"{self.title(n.name)} requires a fragment of a draw", site=n.site or s.site)

    def image(self, role):
        name = self.identifier()
        if name in self.meshes or self.images.setdefault(name, role) != role:
            self.fail(f"conflicting uses of image {name}")
        self.shapes[name] = FIXED[role]
        return Op("image", DEPTH if role == "depth" else Type(role), name=name)

    def target(self):
        """The images of target(a, b, z): colors first, then at most one depth."""
        if self.token not in self.vars and self.token != "in" and self.tokens[self.pos + 1][0] == ",":
            color = self.image("color")
            self.take(",")
            if self.token in self.vars:
                self.fail("Declare both color and depth or use two implicit targets")
            return color, self.image("camera-depth")
        targets = []
        while not targets or self.accept(","):
            use = next((w for w in ("in", "smooth") if self.word(w)), "")
            if use == "smooth":
                self.take("(")
            if use != "in":
                self.check_writable(self.token)
            image = self.image_argument(None)
            if use == "smooth":
                self.take(")")
            if any(t.type == DEPTH for t in targets) or use and (use == "in") != (image.type == DEPTH):
                self.fail("Expected target(color, ..., depth) with at most one depth, which can be marked in")
            targets.append(Op(use, image.type, (image,)) if use else image)
        if targets[0].op == "in":
            self.fail("A draw needs an image to write")
        if len({t.op for t in targets if t.type != DEPTH}) > 1:
            self.fail("Mark all colors smooth or none")
        if len(set(targets)) < len(targets):
            self.fail("The same image is named twice")
        return tuple(targets)

    def temporary(self, name, capacity, kind=Type("Array", I32)):
        return temporary(self.reserved, self.arrays, name, capacity, kind)

    def local(self, name, capacity, kind, meaning=""):
        """A temporary for something in the source, which messages can name."""
        var = self.temporary(name, capacity, kind)
        self.names[var.name] = meaning or name.removeprefix("vg_")
        return var

    def result_entry(self, name, params, result, writable):
        """Turn a whole-stream return into ordinary allocation, launch and return."""
        kind = result if result.array else Type("Array", result)
        dst = self.local("vgOut_" + name, None, kind, f"the result of {name}")
        entry = self.temporary("vgRun_" + name, None).name
        self.result = VOID
        body = tuple(self.gpu_body(name, dst, not result.array))
        kernel = Function("gpu", (*params, dst), body, writable=writable | {dst.name})
        one = Op("literal", I32, name="1")
        if result.array:
            origin = body[-1].args[1]  # The last step makes the result from this array.
            size = axes(shape(origin)) if kind.rank > 1 else (Op("capacity", I32, (origin,)),)
            value = dst
        else:
            size = one,
            value = Op("load", result, (dst, Op("literal", I32, name="0")))
        alloc = Op("let", args=(dst, Op("allocate", kind, size, dst.name)))
        call = Op("call", args=(*params, dst), name=entry)
        wrapper = Function("cpu", params, (alloc, call, Op("return", args=(value,))), result, writable=writable)
        return {entry: kernel, name: wrapper}

    def gpu_body(self, name, output=None, scalar=False):
        self.depth = 1  # Each step is a statement.
        while self.token and (not name or not self.accept("}")):
            if self.token == "parallel":
                before = []
                loop = self.parallel(before)
                yield from (*before, loop)
            elif self.accept("return"):
                if output is None:
                    self.fail("A GPU entry requires an output to return a stream")
                yield from self.steps(self.stream_assignment(output, scalar))
                self.take("}")
                return
            elif self.token in ("int", "float"):
                kind, local = self.kind(), self.identifier()
                self.fresh(local)
                self.take("=")
                slot = self.local("vg_" + local, 1, Type("Array", kind))
                yield from self.steps(self.stream_assignment(slot, scalar=True))
                self.vars[local] = Op("load", kind, (slot, ZERO))
            elif self.token == "Array":
                kind = self.kind()
                local = self.identifier()
                site = self.site(self.pos - 1)
                self.fresh(local)
                if kind.rank > 1:
                    self.fail("A temporary with several dimensions requires CPU scope")
                if self.accept("="):
                    var = self.local("vg_" + local, None, kind)
                    self.arrays[var.name] = kind, None
                    self.array_sites[var.name] = site
                    yield from self.steps(self.stream_assignment(var))
                    self.vars[local] = var
                    continue
                size = self.allocation(kind, local).args[0]
                self.take(";")
                var = self.vars[local] = self.local("vg_" + local, None, kind)
                self.arrays[var.name] = kind, int(size.name) if size.op == "literal" else None
                self.array_sites[var.name] = site
                self.declared.add(var.name)
                if size.op == "length":
                    yield Op("map", args=(var, size.args[0], filled(kind.element, self.records)), name="declared", site=site)
                elif size.op != "literal":
                    yield Op("declared", args=(var, size), name="declared", site=site)
            elif (self.token in ("for", "while", "if", "Image", "Images", "Mesh")
                  or self.tokens[self.pos + 1][0].isidentifier()):
                self.fail("Between its parallel loops a GPU entry allows declarations of int, float and Array, "
                          f"stream assignments and calls of GPU regions, got {self.token}")
            elif self.tokens[self.pos + 1][0] == "(":
                self.region_call = self.pos
                call = self.assignment()
                self.take(";")
                if not isinstance(call, tuple):
                    self.fail("Expected an expandable GPU function")
                yield from call
            else:
                yield from self.steps(self.stream_assignment())
        if output is not None:
            self.fail(f"Missing return from {name}")

    def steps(self, step):
        if isinstance(step, tuple):
            yield from step
            return
        # Normalize named and inline streams before inferring lengths.
        if step.args[1].op == "filter":
            origin = step.args[1]
            tmp = self.local("vgFiltered_" + step.args[0].name, None, origin.args[0].type, "the result of filter")
            self.array_sites[tmp.name] = origin.site or step.site
            self.arrays[tmp.name] = tmp.type, None
            yield Op("filter", args=(tmp, *origin.args))
            step = substitute(step, {origin: tmp})
        yield step

    def compact(self, steps, live, count_only):
        (selected, src, predicate), site = steps[0].args, steps[0].site
        dst, expr = selected, element(src)
        if len(steps) > 1:
            dst, _, value = steps[1].args
            expr = substitute(value, {element(selected): element(src)})
        flags = Op("stream", Type("Stream", BOOL), (src, predicate))
        values = Op("stream", Type("Stream", expr.type), (src, expr))
        self.stage, self.result = "gpu", VOID
        if count_only and dst == selected:
            return self.standard("vgCount", (flags, selected), site)
        body = self.standard("vgCompact", (flags, values, dst), site)
        # An increasing inclusive rank assigns one distinct slot per survivor.
        body = tuple(replace(s, name="compact") if s.op == "parallel" else s for s in body)
        if src.name in live:
            body += self.standard("vgEmpty", (src, dst), site)
        if count_only:
            # Both names must retain the count even if one gets reassigned.
            copies = {n: replace(n, args=(selected, *n.args))
                      for s in body for n in s.walk() if n.op == "publish"}
            body = tuple(substitute(s, copies) for s in body)
        return body

    @located
    def stream_assignment(self, dst=None, scalar=False):
        self.fragment = None
        if dst is None:
            name = self.identifier()
            self.check_writable(name)
            dst = self.variable(name)
            self.take("=")
        if dst.type.image:
            self.fail("Copy an image in CPU scope or in a loop over both lengths")
        kind = dst.type.element if scalar and dst.type.array else dst.type
        if self.tokens[self.pos + 1][0] == "(" and any(map(self.launched, self.visible(self.token))):
            steps = self.call(self.identifier(), dst, kind)
            if isinstance(steps, tuple):
                self.take(";")
                return steps
            value = self.operators(self.fields(steps))
        else:
            value = self.expr()
        self.take(";")
        if (scalar or dst.op == "global" and kind in (I32, F32)) and value.op != "aggregate":
            return scalar_step(dst, self.convert(value, kind))
        if value.type.array and value.type == dst.type:
            value = stream(value)
        if dst.type.array and not scalar and any(a.type.rank != dst.type.rank for a in value.args[:-1]):
            self.fail(f"Expected {dst.type.rank}-dimensional inputs")
        if value.op == "aggregate":
            *origins, expr = value.args
            if value.name == "scan" and dst.type.array and not scalar:
                return Op("scan", args=(dst, *origins, self.convert(expr, dst.type.element)), name="sum")
            if value.name != "scan" and (scalar or dst.op == "global"):
                return Op("reduce", args=(dst, *origins, self.convert(expr, kind)), name=value.name)
            self.fail("Expected an Array for scan or a scalar for reduction")
        if not dst.type.array:
            self.fail("Expected an Array map, scan or scalar reduction")
        if value.op == "filter":
            if dst.type != value.args[0].type:
                self.fail(f"filter preserves the input element type, expected {value.args[0].type}")
            return Op("filter", args=(dst, *value.args))
        if value.op != "stream" or value.args[0].type.name == "Mesh":
            self.fail("Expected map over an Array")
        *sources, expr = value.args
        return Op("map", args=(dst, *sources, self.convert(expr, dst.type.element)))

    @located
    def parallel(self, before):
        self.fragment = None
        self.take("parallel")
        self.take("for")
        self.take("(")
        auto = self.accept("auto")
        if not auto:
            self.take("int")
        names = [self.identifier()]
        while not auto and self.accept(","):
            self.take("int")
            names.append(self.identifier())
            if names[-1] in names[:-1]:
                self.fail(f"Loop variable {names[-1]} is repeated", self.pos-1)
        self.take(":")
        site, targets = self.site(), ()
        if self.accept("range"):
            self.take("(")
            sizes = [self.expr()]
            while self.accept(","):
                sizes.append(self.expr())
            if any(n.type != I32 for n in sizes):
                self.fail("range expects an integer value or array.length()")
            if len(sizes) != len(names) or len(sizes) > 3:
                self.fail("range expects one length for each of 1 to 3 loop variables")
            self.take(")")
            sizes = [n if whole(n) or n.op in ("global", "load", "length", "axis") else self.save(n, before, site)
                     for n in sizes]
            count = sizes[0] if len(sizes) == 1 else Op("range", I32, tuple(sizes), site=site)
            op, kind, args = "parallel", I32, (count,)
        else:
            if not auto:
                self.fail("Expected auto for mesh or raster iteration")
            mesh = self.token
            source = self.expr()
            if source.op == "coverage":
                targets = source.args[2:]
                self.outputs = tuple(t.type.element or VEC4 for t in targets
                                     if t.type.name not in ("Depth", "camera-depth"))
                op, kind, args = "coverage", source.type.element, source.args
            elif source.op == "stream" and source.args[0].op == "mesh" and source.args[1].op == "input":
                op, kind, args = "vertices", source.type.element, source.args[:1]
            else:
                self.fail("Expected writable mesh vertices or fragments")
        self.take(")")
        # A caller's array can have the same name as a library loop index.
        if len(names) > 1:
            var = Op("index", Type("@index", None, len(names)), tuple(
                self.temporary("vg_" + n, None, I32) if self.expanding else Op("var", I32, name=n) for n in names))
        else:
            var = (Op("builtin_var", I32, name="vgIndex") if self.expanding and op == "parallel"
                   else Op("var", kind, name=names[0]))
        self.fragment = var if targets else None
        self.readonly = {n for n, v in self.vars.items() if not v.type.array}
        if op != "vertices":
            self.readonly.update(names)
        outer, self.looping = self.looping, "parallel"
        body = self.skip(self.region(dict(zip(names, axes(var)))))
        self.looping = outer
        if op == "vertices" and updates(Op(op, args=(var,), body=body)):
            self.check_writable(mesh)
        if targets:
            emits = [node for stmt in body for node in stmt.walk() if node.op == "emit"]
            last = [s for s in endings(body) if s and s.op == "emit"]
            if not emits or len(emits) != len(last) or not ends(body, "emit", "discard"):
                self.fail("Every path through a fragment ends in one emit(), over(), add() or discard")
            if len({n.name for n in emits}) > 1:
                self.fail("A draw uses only one of emit(), over() and add()")
            mesh, vertex, *_ = args
            if not self.outputs and body == tuple(emits):  # Nothing to compute for a pixel.
                vertex = replace(vertex, args=vertex.args[:1])
                args = (mesh, vertex, *targets)
            if len({n.args[0] for n in vertex.walk() if n.op == "instance"}) > 1:
                self.fail("A draw requires a single instance domain")
        return Op(op, args=(var, *args), body=body)

    def skip(self, body, done=None):
        """Turn the continue of a parallel loop into branches. Every later check then sees its condition."""
        for k, s in enumerate(body):
            if s.op == "continue":
                return (*body[:k], *([Op("assign", args=(done, TRUE))] if done else ()))
            if not skips((s,)):
                continue
            (yes, no), rest, before = branches(s), body[k+1:], body[:k]
            if yes and yes[-1].op == "continue" and not no:
                return (*before, replace(s, body=(*self.skip(yes, done), *self.other(rest, done))))
            if not done:
                done = self.temporary("vgDone", None, BOOL)
                before += Op("let", args=(done, FALSE)),
            s = replace(s, body=(*self.skip(yes, done), *self.other(no, done)))
            live = Op("if", args=(Op("!", BOOL, (done,)),), body=self.skip(rest, done))
            return (*before, s, live) if rest else (*before, s)
        return body

    def other(self, body, done):
        return (Op("else", body=self.skip(body, done)),) if body else ()

    def region(self, bindings={}):
        outer = self.vars
        self.vars = outer | bindings
        for index in bindings:
            if index in outer:
                self.fail(f"Index {index} hides another variable")
        body = []
        if self.accept("{"):
            while not self.accept("}"):
                body.append(self.statement())
        else:
            body.append(self.statement())
        self.vars = outer
        return tuple(body)

    def loop_body(self):
        outer, self.looping = self.looping, "sequential"
        body = self.region()
        self.looping = outer
        return body

    def convert(self, value, target):
        if value.type == target:
            return value
        if value.type == I32 and target == F32:
            return Op("cast", target, (value,))
        self.fail(f"Expected {target}, got {value.type}")

    def composite(self, kind):
        return kind.name in self.records or kind == MAT4

    def operator(self, name, *args):
        """The function that a struct or a matrix has for this operator, None for the types that the language knows."""
        if any(self.composite(a.type) for a in args) and (functions := self.visible("operator" + name)):
            known = self.resolve(functions, args)
            return self.invoke(known, args, site=self.site(self.pos - 1)) if known else self.unfit(functions, args)

    def binary(self, op, left, right):
        if value := self.operator(op, left, right):
            return value
        if "aggregate" in (left.op, right.op):
            self.fail("Save the result over the whole array in a variable first")
        if left.type == right.type == BOOL and op in ("==", "!="):
            left, right = (Op("cast", I32, (x,)) for x in (left, right))
        a, b = left.type, right.type
        if op in ("&&", "||"):
            if a != BOOL or b != BOOL:
                self.fail(f"{op} requires boolean operands")
            # Keep the right operand lazy, including any external calls.
            arms = (right, Op("literal", BOOL, name="false")) if op == "&&" else (
                Op("literal", BOOL, name="true"), right)
            return Op("select", BOOL, (left, *arms))
        if op in INTEGER:
            if a != I32 or b != I32:
                self.fail(f"{op} requires integer operands")
            return Op(op, I32, (left, right))
        if a == b == STRING and op in ("+", "==", "!="):
            return Op(op, STRING if op == "+" else BOOL, (left, right))
        if a in WIDTH or b in WIDTH:
            kind = a if a in WIDTH else b
            if PREC[op] < PREC["+"] or any(t not in (kind, I32, F32) for t in (a, b)):
                self.fail(f"Invalid {a} {op} {b}")
            return Op(op, kind, tuple(self.convert(v, F32) if v.type == I32 else v for v in (left, right)))
        if a not in (I32, F32) or b not in (I32, F32):
            self.fail(f"Invalid operands of {op}")
        kind = F32 if F32 in (a, b) else I32
        return Op(op, BOOL if PREC[op] < PREC["+"] else kind,
                  (self.convert(left, kind), self.convert(right, kind)))

    def visible(self, name, pos=None):
        """The functions that this name means here."""
        if name in self.vars and self.vars[name].op == "function":
            return self.vars[name].name.split()
        # A library body can only see user functions passed explicitly as arguments.
        own = [] if self.library(pos) else self.overloads[False].get(name, [])
        return own + self.overloads[True].get(name, [])

    def fit(self, function, args):
        """How far these arguments are from the parameters, None if the call cannot mean this function."""
        _, params, *_ = self.signatures[function]
        if len(args) != len(params):
            return None
        if self.vector(function, args):
            return 2
        ranks = [0 if a.type == p.type else 1 if (a.type, p.type) == (I32, F32) else 3 if p.type == AUTO else None
                 for a, p in zip(args, params)]
        return None if None in ranks else max(ranks, default=0)

    def vector(self, function, args):
        """The type of the vectors for which a function of numbers works on each component."""
        stage, params, result, _ = self.signatures[function]
        kinds = {a.type for a in args} - {I32, F32}
        if stage == "gpu" and len(kinds) == 1 and kinds < WIDTH.keys() and {result, *(p.type for p in params)} == {F32}:
            return kinds.pop()

    def resolve(self, functions, args):
        """The program comes before the library, then the closest parameters count. None if no function fits."""
        for library in (False, True):
            ranks = {f: rank for f in functions if self.library(self.signatures[f][3]) == library
                     and (rank := self.fit(f, args)) is not None}
            best = [f for f, rank in ranks.items() if rank == min(ranks.values())]
            if len(best) > 1:
                self.fail("This call equally means " + " and ".join(map(self.described, best)))
            if best:
                return best[0]

    def variable(self, name):
        start = self.pos - 1
        if (self.fragment and name == self.fragment.name and self.tokens[self.pos + 1][0] == "pixel"
                and "pixel" not in self.records.get(self.fragment.type.name, ())):
            self.pos += 2
            return member(Op("builtin_var", VEC4, name="gl_FragCoord"), "xy", self.records, self.fail)
        if name not in self.vars:
            if not self.library() and name in self.meshes:
                self.uses.append(name)
                return Op("mesh", Type("Mesh", self.meshes[name].vertex), name=name)
            if functions := self.visible(name):
                return Op("function", Type("Function"), name=" ".join(functions))
            self.renamed(name, start)
            if self.constant and name.isidentifier():
                self.fail(f"A constant expression cannot read {name}", start)
            problem = "Unknown variable" if name.isidentifier() else "Expected an expression, got"
            self.fail(f"{problem} {name}", start)
        value = self.vars[name]
        if (value is self.globals.get(name) and value.type.value
                and not any(p.name == name for p in self.signatures[self.function][1])):
            self.uses.append(name)
        if value.type.name in self.state and self.accept("."):
            value = member(value, self.identifier(), self.records, self.fail)
        if value.op == "stream" and len(value.args) == 2 and value.args[0].type.array:
            src, expr = value.args
            item = self.array_suffix(src, start)
            if item.op == "load":
                return substitute(expr, {element(src): item})
            return value if item == src else item
        return self.array_suffix(value, start)

    def renamed(self, name, pos):
        if name in REPLACED:
            self.fail(f"{name} is now {REPLACED[name]}", pos)

    def array_suffix(self, value, start):
        kind = value.type
        if kind.name == "Images" and self.accept("["):
            value = Op("layer", Type("Image", kind.element, 2), (value, self.convert(self.expr(), I32)),
                       site=self.site(start))
            self.take("]")
            return self.array_suffix(value, start)
        if kind.image and self.stage == "cpu" and self.token == "[":
            self.fail("CPU code cannot index an image, copy the pixels to an array first")
        if kind != STRING and self.accept("["):
            items = [self.expr()]
            while self.accept(","):
                items.append(self.expr())
            if not (kind.array or kind.image) or any(i.type != I32 for i in items):
                self.fail(f"Invalid array index for {value.name}")
            if len(items) != kind.rank:
                self.fail(f"{value.name} expects {kind.rank} subscripts, got {len(items)}")
            self.take("]")
            if value.op == "layer":
                value, items = value.args[0], [value.args[1], *items]
            index = items[0] if len(items) == 1 else Op("index", Type("@index", None, len(items)), tuple(items))
            return Op("load", kind.element, (value, index), site=self.site(start))
        if (kind.array or kind.image) and self.accept("."):
            word = self.take()
            if kind.image and word in ("level", "levels"):
                if self.stage != "cpu":
                    self.fail(f"{word} requires CPU code", self.pos - 1)
                self.take("(")
                if word == "levels":
                    self.take(")")
                    return Op("levels", I32, (value,))
                value = Op("level", kind, (value, self.convert(self.expr(), I32)), site=self.site(start))
                self.take(")")
                return self.array_suffix(value, start)
            if word != "length":
                self.fail(f"Expected length, got {word}", self.pos - 1)
            self.take("(")
            axis = "" if self.token == ")" else self.take()
            if axis and axis not in tuple("012"[:kind.rank]):
                self.fail(f"{value.name} has no axis {axis}", self.pos - 1)
            self.take(")")
            if value.op == "layer" and self.stage == "gpu":
                # The second argument is a layer to check. Its sides are those of every layer.
                site = self.site(start)
                sides = [Op("axis", I32, value.args, str(k), site=site) for k in (1, 2)]
                return sides[int(axis)] if axis else Op("*", I32, (sides[0], replace(sides[1], args=value.args[:1])))
            return Op("axis", I32, (value,), axis) if axis and kind.rank > 1 else Op("length", I32, (value,))
        return value

    def fields(self, base):
        while (index := base.type == STRING and self.accept("[")) or self.accept("."):
            if base.type == STRING:
                site = self.site(self.pos - 1)
                if index:
                    args, end = (base, self.convert(self.expr(), I32)), "]"
                else:
                    self.take("length")
                    self.take("(")
                    args, end = (base,), ")"
                self.take(end)
                base = Op("builtin", I32, args, "textAt" if index else "textLength", site=site)
            elif base.type.name == "Mesh" and self.accept("vertices"):
                base = stream(base)
            else:
                base = member(base, self.identifier(), self.records, self.fail)
                if base.type.array:
                    base = self.array_suffix(base, self.pos - 1)
        return base

    def elements(self, kind):
        if kind.rank > 1 or kind.name != "Array":
            self.fail("Only a one-dimensional Array has a list of elements")
        self.take("{")
        values = []
        while self.token != "}":
            values.append(self.initializer(kind.element))
            if not self.accept(","):
                break
        self.take("}")
        if not values:
            self.fail("An Array needs at least one element")
        return values

    def fill(self, array, values):
        return [Op("store", args=(array, Op("literal", I32, name=str(i)), x)) for i, x in enumerate(values)]

    def initializer(self, kind):
        if kind.array and self.stage == "cpu" and self.token == "{":
            values = self.elements(kind)
            var = self.temporary("vgList", None, kind)
            size = Op("literal", I32, name=str(len(values)))
            alloc = Op("let", args=(var, Op("allocate", kind, (size,), var.name)))
            return Op("sequence", kind, (var,), body=(alloc, *self.fill(var, values)))
        if kind.name in self.records and self.accept("{"):
            args = []
            for item in self.records[kind.name].values():
                if args:
                    self.take(",")
                args.append(self.initializer(item))
            self.take("}")
            return Op("construct", kind, tuple(args))
        return self.convert(self.expr(), kind)

    def static(self, kind, name):
        return self.settled(self.initializer(kind), f"initializer for {name}")

    def settled(self, value, role):
        """The result of what has to be a constant expression."""
        try:
            return filled(value.type, self.records, constant(value, self.records))
        except (ArithmeticError, ValueError) as error:
            reason, *site = error.args
            self.fail(f"Invalid {role}: {reason}", site=site[0] if site else None)

    def computed(self, value):
        """The result of a constant expression that has one. Everything else stays as it is."""
        try:
            return filled(value.type, self.records, constant(value, self.records))
        except (ArithmeticError, ValueError):
            return value

    def expr(self, minimum=1):
        return self.operators(self.primary(), minimum)

    @nested
    def primary(self, layers=False):
        token = self.take()
        if token == "&":
            borrow_error("A writable borrow is only valid as a call argument", self.site(self.pos - 1))
        if token == "(":
            value = self.expr()
            self.take(")")
        elif token == "-":
            value = self.expr(PREC["*"] + 1)
            own = self.operator("-", value)
            if not own and value.type not in (I32, F32) and value.type not in WIDTH:
                self.fail("Expected number")
            value = own or Op("neg", value.type, (value,))
        elif token in ("!", "~"):
            kind = BOOL if token == "!" else I32
            value = Op(token, kind, (self.expr(PREC["*"] + 1),))
            if value.args[0].type != kind:
                self.fail(f"{token} requires {'a boolean' if token == '!' else 'an integer'} operand")
        elif token.startswith('"'):
            if self.stage != "cpu":
                self.fail("String literals require CPU scope", self.pos - 1)
            try:
                text = json.loads(token)
                text.encode("utf8")
                if "\0" in text:
                    raise ValueError()
            except ValueError:
                self.fail("Expected a UTF-8 string without NUL", self.pos - 1)
            value = Op("literal", STRING, name=text)
        elif NUMBER.fullmatch(token):
            kind = I32 if token.isdecimal() else F32
            if kind == I32 and int(token) >= 2**31:
                self.fail("Integer outside i32 range")
            if kind == F32 and not math.isfinite(float(token.rstrip("fF"))):
                self.fail("Numbers must be finite")
            value = Op("literal", kind, name=token)
        elif token in ("true", "false"):
            value = Op("literal", BOOL, name=token)
        elif token in self.records and self.token == "{":
            if token in self.state and self.stage != "cpu":
                self.fail("Records containing arrays require CPU scope")
            value = self.initializer(Type(token))
        elif self.token == "(":
            value = self.call(token)
            if isinstance(value, tuple) or value.type == VOID:
                self.fail(f"{token} has no return value")
        else:
            value = self.variable(token)
            if value.op == "layer" and self.stage == "gpu" and not layers:
                self.fail(f"Sample {value.args[0].name}[i] or read its pixels")
        return self.fields(value)

    def operators(self, value, minimum=1):
        while PREC.get(self.token, 0) >= minimum:
            op = self.take()
            value = self.binary(op, value, self.expr(PREC[op] + 1))
        return self.choice(value) if minimum == 1 and self.accept("?") else value

    @nested
    def choice(self, test):
        yes = self.expr()
        self.take(":")
        no = self.expr()
        if F32 in (yes.type, no.type):
            yes, no = (self.convert(x, F32) if whole(x) else x for x in (yes, no))
        if test.type != BOOL or yes.type != no.type:
            self.fail("Invalid conditional expression")
        return Op("select", yes.type, (test, yes, no))

    @nested
    def image_argument(self, kind):
        name = self.identifier()
        if name in self.vars or not kind:
            value = self.variable(name)
            if not value.type.image or value.op == "layer" and kind != SAMPLED or not kind and value.type.rank > 2:
                self.fail(f"Expected an image, got {'a layer' if value.op == 'layer' else value.type}")
            return value
        if kind == SAMPLED:
            kind = DEPTH if self.images.get(name) == "depth" else COLOR
        return Op("image", kind, name=name)

    def stream_inputs(self, args):
        sources = [stream(a) if a.type.array or a.op == "filter" else a for a in args]
        if any(s.op != "stream" or s.args[0].type.image for s in sources):
            self.fail("Expected an Array or vertex stream")
        origins = tuple(dict.fromkeys(a for s in sources for a in s.args[:-1]))
        if len(origins) > 1 and any(a.op == "filter" for a in origins):
            self.fail("A variable-length map needs a single input stream")
        if len(origins) > 1 and not all(a.type.array for a in origins):
            self.fail("Cannot combine different mesh origins or mix a mesh and an Array")
        if len({a.type.rank for a in origins}) > 1:
            self.fail("Expected inputs with the same number of dimensions")
        return origins, tuple(s.args[-1] for s in sources)

    def call(self, name, output=None, kind=None):
        site = self.site(self.pos - 1)
        value = self.call_body(name, output, kind, site)
        if isinstance(value, Op) and not value.site:
            return replace(value, site=site)
        return value

    def argument(self, kinds):
        """One argument for a parameter of one of these types."""
        images = [k for k in kinds if k.image or k == SAMPLED]
        new = (self.token.isidentifier() and self.tokens[self.pos + 1][0] in (",", ")")
               and self.token not in ("true", "false", *self.vars, *self.meshes) and not self.visible(self.token))
        if self.stage == "gpu" and images and (new or len(images) == len(kinds)):
            return self.image_argument(images[0])
        if SAMPLED in kinds and self.token in self.vars and self.vars[self.token].type.image:
            value = self.primary(layers=True)  # A pixel can start any expression.
            return value if value.type.image else self.operators(value)
        if self.token == "{" and kinds:
            lists = [k for k in kinds if k.array and k.rank == 1 or k.name in self.records] or kinds
            if len(lists) > 1:
                self.fail("The type of this list is not clear, save it in a variable first")
            return self.initializer(lists[0])
        return self.expr()

    def call_body(self, name, output, kind, site):
        region = self.region_call == self.pos - 1
        self.take("(")
        if name in ("depthOnly", "target"):
            if name == "target":
                targets = self.target()
            elif self.token in self.vars:
                self.check_writable(self.token)
                targets = self.convert(self.image_argument(None), DEPTH),
            else:
                targets = self.image("depth"),
            self.take(")")
            return Op("target", Type("Target"), targets)
        functions = self.visible(name)
        if not functions:
            self.renamed(name, self.pos - 2)
        params = [self.signatures[f][1] for f in functions]
        args, marks = [], []
        while self.token != ")":
            borrow, place = self.accept("&"), self.site()
            if borrow:
                self.check_writable(self.token)
            marks.append((borrow, place))
            kinds = [p[len(args)].type for p in params if len(args) < len(p)]
            if name in SAMPLES and self.stage == "gpu" and not args:
                kinds.insert(0, SAMPLED)
            args.append(self.argument(list(dict.fromkeys(kinds))))
            if borrow and not location(args[-1]):
                borrow_error("Borrow a variable or field, not an element or temporary", site)
            if not self.accept(","):
                break
        self.take(")")
        args = tuple(args)
        known = self.resolve(functions, args)
        if not known:
            if value := self.language(name, args, site, functions):
                if place := next((place for borrow, place in marks if borrow), None):
                    borrow_error("Unexpected writable argument", place)
                return value
            if name in self.records and not functions:
                self.fail(f"{name} is a struct, write {name}{{...}}", site=site)
            if not functions:
                self.fail(f"Unknown function {name}")
            if len(functions) > 1:
                self.unfit(functions, args)
            known = functions[0]  # Its own checks say what is wrong.
        for (borrow, place), param in zip(marks, self.signatures[known][1]):
            required = param.name in self.writable[known]
            if required != borrow:
                hint = "pass &" + param.name if required else "remove &"
                borrow_error(f"{name}: {hint} for parameter {param.name}", place)
        return self.known_call(known, args, output, kind, site, region)

    def language(self, name, args, site, functions):
        """A call of a function of the language, None if it has none of this name. Others can have it as well."""
        def fail(message, site=None):
            if functions:
                self.unfit(functions, args, f". In the language: {message}")
            self.fail(message, site=site)

        if name in NUMERIC or name in ("ivec2", "mat4"):
            return constructor(NUMERIC.get(name) or Type(name), args, fail)
        if name in ("clear", "present"):
            if self.stage != "cpu" or len(args) != (2 if name == "clear" else 1):
                fail(f"Invalid CPU {name} call")
            if name == "present":
                self.convert(args[0], COLOR)
            else:
                if not args[0].type.image:
                    fail("clear expects an image")
                args = args[0], self.convert(args[1], args[0].type.element)
            return Op(name, args=args)
        if name == "publish" and self.library():
            if len(args) != 2 or not args[0].type.array or args[1].type != I32:
                fail("publish expects an output and an integer length")
            return Op("publish", args=args)
        if name == "merge" and self.library():
            return Op("merge", args=args)
        if name == "print":
            if len(args) != 1 or args[0].type not in (I32, F32, BOOL, STRING) or self.stage != "cpu":
                fail("print expects a CPU scalar")
            return Op("call", VOID, args, name)
        if self.stage == "cpu" and name in CPU:
            if args:
                fail(f"{name} takes no arguments")
            return Op("builtin", CPU[name], args, name)
        streams = name in ("sum", "scan", "filter", "map") or name in ("max", "dot") and any(a.type.array for a in args)
        if streams:
            self.needs_launch()
            if self.stage == "cpu":
                fail(f"{name} over an array requires a GPU function", site=site)
        if name in ("sum", "scan") or (name == "max" and len(args) == 1):
            if (self.result not in (VOID, AUTO) or len(args) != 1
                    or not (args[0].type.array or args[0].op in ("stream", "filter"))):
                fail(f"{name} expects one Array stream")
            origins, (value,) = self.stream_inputs(args)
            if origins[0].type.name == "Mesh" or value.type not in (I32, F32):
                fail(f"{name} requires int or float elements")
            if name == "scan" and origins[0].type.rank > 1:
                fail("scan expects a one-dimensional Array")
            return Op("aggregate", Type("Aggregate", value.type), (*origins, value), name)
        if name == "dot" and len(args) == 2 and (args[0].type.array or args[0].op == "stream"):
            return self.standard("vgArrayDot", args)
        if name == "instance":
            if self.fragment or self.stage != "gpu" or self.result not in (VOID, AUTO):
                fail("instance requires a vertex expression")
            if len(args) != 1 or not args[0].type.array or args[0].type.rank > 1:
                fail("instance expects a one-dimensional Array")
            return Op("instance", args[0].type.element, args)
        if name == "filter":
            if (len(args) < 2 or not args[0].type.array
                    or args[1].op != "function" or any(a.type.element for a in args[2:])):
                fail("filter expects an Array, a GPU predicate and optional values")
            src = args[0]
            if src.type.rank > 1:
                fail("filter expects a one-dimensional Array")
            predicate = self.applied(args[1], (stream(src).args[-1], *args[2:]), site)
            if predicate.type != BOOL:
                fail("filter predicate must return bool")
            return Op("filter", Type("Stream", src.type.element), (src, predicate))
        if name == "map":
            pos = next((i for i, a in enumerate(args) if a.op == "function"), -1)
            if pos < 1:
                fail("map expects a stream and a GPU function")
            origins, elements = self.stream_inputs(args[:pos])
            values = args[pos + 1:]
            if any(a.type.element for a in values):
                fail("map expects streams before the function and values after it")
            mapped = self.applied(args[pos], elements + values, site)
            if mapped.type not in (*NUMERIC.values(), MAT4) and mapped.type.name not in self.records:
                fail(f"Invalid map result {mapped.type}")
            return Op("stream", Type("Stream", mapped.type), (*origins, mapped))
        if name in ("reshape", "flatten") and self.stage == "cpu":
            sizes = args[1:]
            if (not args or args[0].type.name != "Array" or any(n.type != I32 for n in sizes)
                    or (args[0].type.rank == 1 or sizes if name == "flatten" else len(sizes) not in (2, 3))):
                fail(f"Invalid {name} arguments")
            kind = replace(args[0].type, rank=len(sizes) or 1)
            var = self.temporary("vgShaped", None, kind)
            view = Op("let", args=(var, Op("reshape", kind, args, site=site)))
            return Op("sequence", kind, (var,), body=(view,))
        if name == "mesh" and self.stage == "cpu":
            source, *indices = [a.type for a in args] or [VOID]
            if (source.name != "Array" or source.rank > 1 or source.element.name not in self.records
                    or indices not in ([], [Type("Array", I32)])):
                fail("mesh expects an Array of vertex records and an optional Array<int>")
            return Op("build", Type("Mesh", source.element), args)
        if name in ("front", "back") and self.stage == "gpu":
            if len(args) != 1 or args[0].op != "mesh":
                fail(f"{name} expects a mesh")
            return Op(name, args[0].type, args)
        if name == "coverage":
            return self.coverage(args)
        if name in CPU:
            fail(f"{name} requires CPU")
        if name in SAMPLES:
            if self.stage != "gpu":
                fail(f"{name} requires GPU code")
            fits = 2 <= len(args) <= 3 and args[0].type.image
            if name == "cube":
                if not fits or args[0].op == "layer" or args[0].type.rank < 3:
                    fail("cube expects Images, a direction and an optional level")
            elif not fits or args[0].type.rank > 2 or name == "tile" and args[0].type == DEPTH:
                fail(f"{name} expects an image, a position and an optional level")
            image, *args = args
            args = tuple(map(self.convert, args, (VEC3 if name == "cube" else VEC2, F32)))
            return Op("sample", image.type.element, (image, *args), name)
        if name == "mipmaps" and self.stage == "cpu":
            if len(args) != 1 or not args[0].type.image or args[0].type == DEPTH:
                fail("mipmaps expects an image")
            return Op("mipmaps", args[0].type, args)

    def unfit(self, functions, args, more=""):
        self.fail(f"No {self.title(functions[0])} takes ({', '.join(str(a.type) for a in args)}). There is "
                  + ", ".join(map(self.described, functions)) + more)

    def known_call(self, function, args, output, kind, site, region):
        library = self.library(self.signatures[function][3]) and self.title(function)
        if not self.library() and library in PRIVATE:
            self.fail(f"{library} is private to the stream library", site=site)
        if library == "scatterAdd":
            return self.scatter(args, site)
        if output is not None and not self.launched(function):
            if self.signatures[function][2] == VOID:
                self.fail(f"{self.title(function)} has no return value")
            output = None
        if output is not None:
            result = self.signatures[function][2]
            if result.array and result != kind or not output.type.array and output.op != "global":
                self.fail(f"Invalid result destination for {self.title(function)}")
            if result != kind:
                slot = self.local("vg_" + self.title(function), 1, Type("Array", result))
                value = self.convert(Op("load", result, (slot, ZERO)), kind)
                return *self.invoke(function, args, slot, site, region), scalar_step(output, value)
        return self.invoke(function, args, output, site, region)

    def applied(self, function, args, site):
        """Call a function that was itself an argument."""
        functions = function.name.split()
        known = functions[0] if len(functions) == 1 else self.resolve(functions, args)
        return self.invoke(known, args, site=site) if known else self.unfit(functions, args)

    def standard(self, name, args, site=None):
        """Call a function that the compiler needs from the library."""
        if name not in self.overloads[True]:
            self.fail(f"Missing VG library function {name}")
        return self.invoke(self.overloads[True][name][0], args, site=site)

    def invoke(self, name, args, output=None, site=None, region=False):
        stage, params, result, start = self.signatures[name]
        region = output is not None or result == VOID and (region or any(p.type == AUTO for p in params))
        if self.stage == "gpu" and stage == "cpu":
            self.fail(f"{self.title(name)} requires the CPU")
        if self.fit(name, args) is None:
            self.unfit([name], args)
        if region and (self.stage != "gpu" or self.result != VOID):
            self.needs_launch()
            self.fail("Generic GPU regions require a GPU entry")
        if self.stage == "gpu" and result == VOID and not region:
            self.needs_launch()
            self.fail("GPU entry calls require the CPU")
        if self.stage == "gpu" and output is None and self.launched(name):
            self.needs_launch()
            self.fail("Calls returning storage require a whole GPU entry")
        # A constant expression is evaluated before the functions exist, so it needs the formula.
        formula = self.constant and stage == "gpu" and self.tokens[start][0] == "return"
        hosted = (self.stage == "cpu" and stage == "gpu" and result != VOID and not formula
                  and not self.launched(name))
        vector = self.vector(name, args)
        if vector:
            result = vector
            actual = tuple(a if a.type == vector else Op("construct", vector, (self.convert(a, F32),)) for a in args)
        else:
            actual = tuple(a if p.type == AUTO else self.convert(a, p.type) for a, p in zip(args, params))
        if stage == "gpu" and name in self.externals:
            node = Op("builtin", result, actual, self.title(name), site=site)
            self.instructions.add(instruction(node))
            return node
        if vector:
            return self.components(name, vector, actual, site)
        copy = self.typed(name, actual, site) if result == AUTO and not formula else None
        if hosted and (result == AUTO and not copy or any(a.type.image for a in actual)):
            self.fail("Cannot call a shader helper from the CPU")
        if copy:
            name, result = copy, self.signatures[copy][2]
            actual = tuple(a for a in actual if a.op != "function")
        inline = result == AUTO or region or formula
        uses = [] if inline else self.body_uses.setdefault(name, [])  # Each expansion has its own callbacks.
        self.uses.append(Call(name, actual, site, uses))
        if not inline:
            if self.stage == "gpu" and any(a.type.resource and a.op not in ("var", "image") for a in actual):
                self.fail("Expected the name of an array or image")
            if hosted:
                name = self.hosted(name, site)
            elif self.library(start) and name not in self.functions and name not in self.work:
                self.work.append(name)
            return Op("call", result, actual, name)
        if name in self.expanding:
            self.fail(f"Recursive GPU helper {name}")
        # Specialize with typed arguments, never substitute source text.
        self.expanding.add(name)
        saved = self.pos, self.depth, self.vars, self.fragment, self.readonly, self.uses, self.entry
        caller, context = self.function, self.context
        if self.library(start):
            self.entry = self.entry or site or self.site(self.pos - 1)
        else:
            self.context = (*context, (site or self.site(self.pos - 1)).label())
            self.entry = None
        self.function = name
        self.uses = uses
        self.pos, self.depth = start, 0
        self.vars = self.scope().copy()
        # The formula can use an argument many times.
        self.vars.update((p.name, self.computed(a) if formula else a) for p, a in zip(params, actual))
        if region:
            before, private = [], {}
            for p, arg in zip(params, actual):
                if self.element(arg.type):
                    self.vars[p.name] = self.save(arg, before, site)
                elif arg.op != "stream" and any(n.op not in ("var", "mesh", "function") for n in arg.walk()):
                    self.fail("GPU region arguments require storage, functions or value snapshots", site=site)
                elif p.name not in self.writable[name]:
                    self.vars[p.name] = self.keep(arg, p.name, private)
            steps = list(self.gpu_body(name, output, output is not None and not result.array))
            value = (*before, *self.release(name, steps, private, site))
        else:
            self.take("return")
            value = self.expr() if result == AUTO else self.initializer(result)
            self.take(";")
            self.take("}")
        self.pos, self.depth, self.vars, self.fragment, self.readonly, self.uses, self.entry = saved
        self.function, self.context = caller, context
        self.expanding.remove(name)
        return value

    def components(self, name, kind, args, site):
        """Call a function of numbers for each component. A function of its own evaluates the arguments only once."""
        def result(vectors):
            return Op("construct", kind, tuple(
                self.invoke(name, [member(v, c, self.records, self.fail) for v in vectors], site=site)
                for c in "xyzw"[:WIDTH[kind]]))

        if self.constant:
            return result(args)
        key = name, kind, self.stage
        if key not in self.copies:
            copy = self.copies[key] = self.separate(name)
            params = tuple(replace(p, type=kind) for p in self.signatures[name][1])
            caller, self.uses = self.uses, self.body_uses.setdefault(copy, [])
            body = Op("return", args=(result(params),), site=site)
            self.functions[copy] = Function(self.stage, params, (body,), kind)
            self.uses = caller
            self.signatures[copy] = self.stage, params, kind, self.signatures[name][3]
            self.writable[copy] = frozenset()
        copy = self.copies[key]
        self.uses.append(Call(copy, args, site, self.body_uses[copy]))
        return Op("call", kind, args, copy)

    def save(self, value, steps, site):
        """Evaluate a value once, before the steps that follow. See inline_scalars."""
        if value.op in ("literal", "var"):
            return value
        if value.type == BOOL:  # No buffer holds one.
            return Op("!=", BOOL, (self.save(Op("cast", I32, (value,)), steps, site), ZERO))
        slot = self.temporary("vgSaved", 1, Type("Array", value.type))
        steps.append(replace(scalar_step(slot, value), site=site))
        return Op("load", value.type, (slot, ZERO))

    def keep(self, arg, param, private):
        """Give all that an argument reads names of its own, which no write in the callee can mean."""
        names = {n.name: new for new, n in private.items()}
        for n in arg.walk():
            if n.name not in names and (n.type.value and n.op in ("var", "mesh") or n.op in ("global", "call")):
                names[n.name] = self.temporary("vgInput_" + param, None).name
                private[names[n.name]] = n
        return rename(arg, names)

    def release(self, name, steps, private, site):
        """Return to the original names. What the callee writes too early needs a copy from before the call."""
        before = []
        for new, old in private.items():
            key, var = resource_name(old), replace(old, name=new)
            if old.type.rank > 1 or not any(s.op in ("map", "filter", "scan") and s.args[0] == old for s in steps):
                # Only a whole assignment in one dimension can change the extent. Otherwise it needs no copy.
                sizes = {n: replace(n, args=(old, *n.args[1:])) for s in steps for n in s.walk()
                         if n.op in ("length", "axis") and n.args[0] == var}
                steps = [substitute(s, sizes) for s in steps]
            written = overwritten(steps, new)
            if old.op == "call":
                # An outer expansion may have given the function a name of its own as well.
                self.reads = [(who, old.name if f == new else f, *rest) for who, f, *rest in self.reads]
                self.reads.append((name, old.name, written, site))
            elif key in written and old.op == "global":
                steps = [substitute(s, {var: self.save(old, before, site)}) for s in steps]
            elif key in written:
                if old.type.name != "Array" or old.type.rank > 1:
                    borrow_error(f"{name}: save the input of {new[8:]} in CPU scope first", site)
                self.arrays[new] = old.type, None
                self.array_sites[new] = site
                before.append(Op("map", args=(var, old, element(old)), site=site))
                continue
            steps = [rename(s, {new: old.name}) for s in steps]
        # Two names may have become one input.
        return (*before, *(replace(s, args=(s.args[0], *dict.fromkeys(s.args[1:-1]), s.args[-1]))
                           if s.op in STREAM_OPS else s for s in steps))

    def element(self, kind):
        """Is this one value? A record may have the name of a type of the compiler, such as Stream."""
        return kind in (*NUMERIC.values(), MAT4, BOOL) or (
            not kind.element and kind.name in self.records and kind.name not in self.state)

    def typed(self, name, args, site):
        """The ordinary function that an auto function is for these arguments. None if it works on streams."""
        _, params, _, start = self.signatures[name]
        values = [(p, a) for p, a in zip(params, args) if a.op != "function"]
        if not all(self.element(a.type) or a.type.array for _, a in values):
            return None
        key = name, *(a.name if a.op == "function" else a.type for a in args)
        if key in self.copies:
            if self.copies[key] == "":
                self.fail(f"Recursive GPU helper {name}")
            return self.copies[key]
        self.copies[key] = ""
        copy = self.temporary(name, None).name
        self.signatures[copy] = "gpu", tuple(replace(p, type=a.type) for p, a in values), AUTO, start
        self.writable[copy] = self.writable[name]
        self.origins[copy] = name, {p.name: a for p, a in zip(params, args) if a.op == "function"}
        caller = self.__dict__.copy()
        if self.library(start):
            self.entries[copy] = self.entry or site or self.site(self.pos - 1)
        else:
            self.callers += *self.context, (site or self.site(self.pos - 1)).label()
        self.context, self.expanding, self.looping = (), set(), False
        fn = self.definition(name, *self.enter(copy))
        self.__dict__.update(caller)
        if self.element(fn.result) and not any(n.op == "instance" for s in fn.body for n in s.walk()):
            self.signatures[copy] = *self.signatures[copy][:2], fn.result, start
            self.functions[copy] = fn
            self.copies[key] = copy
        else:
            del self.signatures[copy], self.body_uses[copy]
            self.copies[key] = None
        return self.copies[key]

    def hosted(self, name, site):
        """The CPU gets its own copy of a GPU helper, checked by the rules for CPU code."""
        copy = self.hosted_prefix + name
        if copy not in self.signatures:
            self.signatures[copy] = "cpu", *self.signatures[name][1:]
            self.writable[copy] = frozenset()
            self.origins[copy] = self.origins.get(name, (name, {}))
            if self.library(self.signatures[name][3]):
                self.entries[copy] = self.entry or site or self.site(self.pos - 1)
            self.work.append(copy)
        return copy

    def scatter(self, args, site):
        ints = Type("Array", I32)
        single_value = len(args) == 3 and args[1].type == I32
        sources = args[:1] if single_value else args[:2]
        origins = [a.args[0] if a.op == "stream" and len(a.args) == 2 else a for a in sources]
        if (len(args) != 3 or args[2].type != ints
                or any(a.type not in (ints, Type("Stream", I32)) for a in sources)
                or any(not a.type.array or a.type.rank > 1 for a in origins)):
            self.fail("scatterAdd expects int keys, int values and int bins, each from one Array", site=site)
        *before, loop = self.standard("vgScatterOne" if single_value else "scatterAdd", args, site)
        lengths = (Op("length", I32, (a,)) for a in origins[1:] if a != origins[0])
        return (*before, replace(loop, args=(*loop.args, *lengths)))

    def coverage(self, args):
        if (len(args) != 3 or args[0].op != "stream" or args[1].op != "stream"
                or args[2].op != "target"):
            self.fail("coverage expects positions, attributes and a target")
        positions, attributes, destination = args
        mesh = positions.args[0]
        side = mesh.op if mesh.op in ("front", "back") else ""
        if mesh.type.name != "Mesh" or mesh != attributes.args[0]:
            self.fail("Both vertex streams must have the same mesh origin")
        clip, payload = positions.args[-1], attributes.args[-1]
        if clip.type != VEC4:
            self.fail("Clip positions must be vec4")
        targets = destination.args
        vertex = Op("export", args=(clip, payload), name=side)
        mesh = mesh.args[0] if side else mesh
        return Op("coverage", Type("Fragments", payload.type), (mesh, vertex, *targets))

    def check_writable(self, name):
        if (not self.library() and self.function in self.expanding
                and name not in self.writable[self.function]
                and any(p.name == name for p in self.signatures[self.function][1])
                and self.vars[name].type.value):
            borrow_error(f"{self.function}: {name} is read-only, mark the parameter and argument with &", self.site())

    def texel(self, old, value, field):
        """A pixel is written whole. The other components keep their old value."""
        names = "xyzw"[:WIDTH[old.type]]
        group = next(g for g in ("xyzw", "rgba", "stpq") if set(field) <= set(g))
        chosen = [names[group.index(c)] for c in field]

        def lane(c):
            if c not in chosen:
                return member(old, c, self.records, self.fail)
            return value if value.type == F32 else member(value, names[chosen.index(c)], self.records, self.fail)

        return Op("construct", old.type, tuple(map(lane, names)))

    def emission(self):
        """One value, or a struct with one field for each image."""
        self.take(".")
        blend = self.take()
        self.take("(")
        kinds = self.outputs
        if blend != "emit":
            if set(kinds) != {VEC4}:
                self.fail(f"{blend} requires images of vec4")
            kinds = (VEC4 if blend == "over" else VEC3,) * len(kinds)
        args = () if self.token == ")" else (self.expr(),)
        given = tuple(t for a in args for t in self.records.get(a.type.name, {"": a.type}).values())
        allowed = [(VEC3,), kinds] if blend == "emit" and kinds == (VEC4,) else [kinds]
        if given not in allowed:
            expected, got = (" or ".join(f"({', '.join(map(str, k))})" for k in x) for x in (allowed, [given]))
            self.fail(f"{blend} expects {expected}, got {got}")
        self.take(")")
        return Op("emit", args=args, name=blend if blend != "emit" else "")

    def assignment(self):
        prefix = self.take() if self.token in ("++", "--") else None
        name = self.identifier()
        if self.token == "(":
            return self.call(name)
        if self.fragment and name == self.fragment.name and self.tokens[self.pos + 1][0] in ("emit", "over", "add"):
            return self.emission()
        self.check_writable(name)
        base = self.variable(name)
        target = self.fields(base)
        if self.stage == "cpu" and target.type.value and self.accept("="):
            return Op("assign", args=(target, self.initializer(target.type)), site=target.site)
        if self.stage == "gpu" and (target.type.resource or base.op == "global"):
            self.needs_launch()
        if target.type.resource or target.op == "builtin" or base.op not in ("var", "global", "load", "member"):
            self.fail("Invalid assignment target")
        swizzle = target.name if target.op == "member" and target.args[0].type in WIDTH else ""
        if len(set(swizzle)) < len(swizzle):
            self.fail(f"Repeated component in {swizzle}")
        if self.stage == "gpu" and (name in self.readonly or
                                    (base.op == "load" and (self.fragment or self.result != VOID))):
            self.fail(f"Cannot assign to {name}")
        if base.op == "load" and base.args[0].type == DEPTH:
            self.fail(f"Only a draw writes {name}")
        op = prefix or self.take()
        wide = self.stage == "cpu" and len(swizzle) > 1
        # Bind the location once, but check the live extent again on writeback.
        binding = None
        if (self.stage == "cpu" and base.op == "load" and (op != "=" or wide)
                and base.args[1].op != "literal"):
            array, index = base.args
            saved = self.temporary("vgIndex", None, index.type)
            binding = Op("let", args=(saved, index))
            location = replace(base, args=(array, saved))
            target = substitute(target, {base: location})
            base = location
        if base.op == "load" and base.args[0].type.image and base.args[0].type.rank != 2:
            self.fail(f"A loop writes images created with two lengths, not {base.args[0].name}")
        if op in ("++", "--"):
            value = self.binary(op[0], target, Op("literal", I32, name="1"))
        elif op in ("=", "+=", "-=", "*=", "/=", "%="):
            value = self.initializer(target.type) if op == "=" else self.binary(op[0], target, self.expr())
        else:
            self.fail("Expected assignment")
        value = self.convert(value, target.type)
        if wide:
            # CPU code writes one component at a time.
            saved = self.temporary("vgValue", None, value.type)
            lanes = (self.written(base, replace(target, type=F32, name=lane), Op("member", F32, (saved,), k))
                     for lane, k in zip(target.name, "xyzw"))
            return Op("block", body=(*filter(None, (binding,)), Op("let", args=(saved, value)), *lanes))
        store = self.written(base, target, value)
        return Op("sequence", args=(store,), body=(binding,)) if binding else store

    def written(self, base, target, value):
        if base.op == "load":
            fields = []
            while target.op == "member":
                fields.append(target.name)
                target = target.args[0]
            if fields and base.args[0].type.image:
                value, fields = self.texel(base, value, *fields), ()
            return Op("store", args=(*base.args, value), name=".".join(reversed(fields)), site=base.site)
        return Op("assign", args=(target, value))

    @located
    @nested
    def statement(self):
        if self.accept("return"):
            if self.result == VOID and self.token == ";":
                if self.stage == "gpu":
                    self.fail("Use continue to end an iteration")
                self.take(";")
                return Op("return")
            value = self.expr() if self.result == AUTO else self.initializer(self.result)
            self.result = value.type  # The first return tells the type of an auto function.
            self.take(";")
            return Op("return", args=(value,))
        if self.token in ("break", "continue"):
            if self.token == "continue" and self.looping == "parallel" and self.fragment:
                self.fail("Use discard to end a fragment")
            if self.looping != "sequential" and (self.token == "break" or not self.looping):
                self.fail(f"{self.token} requires a sequential loop")
            op = self.take()
            self.take(";")
            return Op(op)
        if self.accept("discard"):
            if not self.fragment:
                self.fail("discard requires a fragment")
            self.take(";")
            return Op("discard")
        if self.accept("for"):
            self.take("(")
            outer = self.vars
            self.vars = outer.copy()
            init = self.statement()
            condition = self.expr()
            if init.op != "let" or condition.type != BOOL:
                self.fail("Expected a loop variable and condition")
            self.take(";")
            step = self.assignment()
            self.take(")")
            body = self.loop_body()
            self.vars = outer
            return Op("for", args=(init, condition, step), body=body)
        if self.token in ("if", "while"):
            op = self.take()
            self.take("(")
            test = self.expr()
            if test.type != BOOL:
                self.fail("Expected a bool condition")
            self.take(")")
            body = self.region() if op == "if" else self.loop_body()
            if op == "if" and self.accept("else") and (other := self.region()):
                body += Op("else", body=other),
            return Op(op, args=(test,), body=body)
        if self.token in ("parallel", "Array"):
            self.needs_launch()
        if self.token in ("Array", "Image", "Images", "Depth", "Mesh"):
            if self.stage != "cpu":
                self.fail("Local storage requires CPU scope")
            kind = self.kind(formats=True)
            name = self.identifier()
            self.fresh(name)
            if name in self.meshes:
                self.fail(f"Duplicate variable {name}, see {self.places[name]}")
            if not self.format and self.accept("="):
                value = self.initializer(kind)
            elif kind.name == "Mesh":
                self.fail("Local Mesh requires an initial value")
            elif self.token == "=":
                self.fail(f"{name} takes the format of its value, leave out {self.format}")
            else:
                value = self.allocation(kind, name)
            var = Op("mesh" if kind.name == "Mesh" else "var", kind, name=name)
            self.vars[name] = var
            result = Op("let", args=(var, value))
        elif (self.token in NUMERIC or self.token in ("mat4", "string", "bool")
              or self.token in self.records and self.tokens[self.pos + 1][0].isidentifier()):
            kind = BOOL if self.accept("bool") else self.kind(self.stage)
            name = self.identifier()
            self.fresh(name)
            self.take("=")
            value = self.initializer(kind)
            var = self.temporary("vg_" + name, None, kind) if self.expanding else Op("var", kind, name=name)
            self.vars[name] = var
            result = Op("let", args=(var, value))
        else:
            result = self.assignment()
            if isinstance(result, tuple):
                self.fail("GPU regions must be called directly from a GPU entry")
        self.take(";")
        return result
