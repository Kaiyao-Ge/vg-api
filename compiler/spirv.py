"""Write shaders as SPIR-V 1.5 modules, straight from the typed program."""
from ctypes import c_float, c_int32
import struct

from .access import counted_range
from .collectives import GROUP_SIZE, TILE
from .ir import (BOOL, DEPTH, F32, I32, MAT4, VEC2, VEC3, VEC4, VOID, Op, Type, attachments, branches, colors, helpers,
                 resource_name, step_first)
from .layout import constant
from .shapes import axes, unfold
from .streams import substitute
from .vgtypes import IVEC2, WIDTH, member

CODES = {
    "Name": 5, "String": 7, "Line": 8, "ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14, "EntryPoint": 15,
    "ExecutionMode": 16, "Capability": 17, "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22,
    "TypeVector": 23, "TypeMatrix": 24, "TypeImage": 25, "TypeSampler": 26, "TypeSampledImage": 27, "TypeArray": 28,
    "TypeRuntimeArray": 29, "TypeStruct": 30, "TypePointer": 32, "TypeFunction": 33,
    "ConstantTrue": 41, "ConstantFalse": 42, "Constant": 43, "ConstantComposite": 44,
    "Function": 54, "FunctionParameter": 55, "FunctionEnd": 56, "FunctionCall": 57, "Variable": 59, "Load": 61,
    "Store": 62, "AccessChain": 65, "ArrayLength": 68, "Decorate": 71, "MemberDecorate": 72, "VectorShuffle": 79,
    "CompositeConstruct": 80, "CompositeExtract": 81, "Transpose": 84, "SampledImage": 86, "ImageSampleImplicitLod": 87,
    "ImageSampleExplicitLod": 88, "ImageFetch": 95, "ImageRead": 98,
    "ImageWrite": 99, "ConvertFToS": 110, "ConvertSToF": 111,
    "Bitcast": 124, "SNegate": 126, "FNegate": 127, "IAdd": 128, "FAdd": 129, "ISub": 130, "FSub": 131,
    "IMul": 132, "FMul": 133, "SDiv": 135, "FDiv": 136, "SMod": 139, "FMod": 141, "MatrixTimesVector": 145,
    "Dot": 148, "LogicalOr": 166, "LogicalAnd": 167, "LogicalNot": 168, "Select": 169, "IEqual": 170, "INotEqual": 171,
    "SGreaterThan": 173, "SGreaterThanEqual": 175, "ULessThan": 176, "SLessThan": 177, "ULessThanEqual": 178,
    "SLessThanEqual": 179, "FOrdEqual": 180, "FUnordNotEqual": 183, "FOrdLessThan": 184, "FOrdGreaterThan": 186,
    "FOrdLessThanEqual": 188, "FOrdGreaterThanEqual": 190, "ShiftRightArithmetic": 195, "ShiftLeftLogical": 196,
    "BitwiseOr": 197, "BitwiseXor": 198, "BitwiseAnd": 199, "Not": 200, "ControlBarrier": 224,
    "AtomicLoad": 227, "AtomicCompareExchange": 230, "AtomicIAdd": 234, "Phi": 245, "LoopMerge": 246,
    "SelectionMerge": 247, "Label": 248, "Branch": 249, "BranchConditional": 250, "Kill": 252, "Return": 253, "ReturnValue": 254,
    "Unreachable": 255, "CopyLogical": 400}
TERMINATORS = {"Branch", "BranchConditional", "Kill", "Return", "ReturnValue", "Unreachable"}
BINARY = {
    "+": ("IAdd", "FAdd"), "-": ("ISub", "FSub"), "*": ("IMul", "FMul"), "/": ("SDiv", "FDiv"), "%": ("SMod", "FMod"),
    "==": ("IEqual", "FOrdEqual"), "!=": ("INotEqual", "FUnordNotEqual"),
    "<": ("SLessThan", "FOrdLessThan"), "<=": ("SLessThanEqual", "FOrdLessThanEqual"),
    ">": ("SGreaterThan", "FOrdGreaterThan"), ">=": ("SGreaterThanEqual", "FOrdGreaterThanEqual"),
    "&": ("BitwiseAnd",), "|": ("BitwiseOr",), "^": ("BitwiseXor",), "<<": ("ShiftLeftLogical",),
    ">>": ("ShiftRightArithmetic",)}
UNARY = {"!": "LogicalNot", "~": "Not"}
BUILTINS = {"dot": "Dot", "mod": "FMod", "transpose": "Transpose", "mat4": "CompositeConstruct"}
EXTENDED = {"abs": 4, "floor": 8, "fract": 10, "radians": 11, "sin": 13, "cos": 14, "tan": 15, "atan": 18,
            "pow": 26, "exp": 27, "log": 28, "sqrt": 31, "inverse": 34, "min": 37, "max": 40, "clamp": 43, "mix": 46,
            "step": 48, "smoothstep": 49, "length": 66, "cross": 68, "normalize": 69, "reflect": 71}
ATAN2 = 25
INTEGER = {"abs": 5, "min": 39, "max": 42, "clamp": 45}
LOD = 2  # The image operand of an explicit level.
SAMPLERS = {"sample": 0, "tile": 1, "nearest": 2}  # Bindings of set 1 in runtime/pipelines.hpp.
INPUTS = {"gl_NumWorkGroups": 24, "gl_WorkGroupID": 26, "gl_LocalInvocationID": 27, "gl_GlobalInvocationID": 28}
UNIFORM, INPUT, OUTPUT, WORKGROUP, PRIVATE, FUNCTION, PUSH, BUFFER = 0, 1, 3, 4, 6, 7, 9, 12  # Storage classes
BLOCK, STRIDE, BUILTIN, FLAT, READONLY, WRITEONLY, LOCATION, BINDING, SET, OFFSET = 2, 6, 11, 14, 24, 25, 30, 33, 34, 35
COLUMNS, COLUMN_STRIDE = 5, 7
VERTEX, FRAGMENT, COMPUTE = 0, 4, 5  # Execution models
UINT = Type("@uint")  # No record can have such a name.
IVEC3 = Type("@ivec3")
CUBE = Type("@cube")
LANES = WIDTH | {IVEC2: 2, IVEC3: 3}
SCALARS = {I32: ("TypeInt", 32, 1), UINT: ("TypeInt", 32, 0), F32: ("TypeFloat", 32), BOOL: ("TypeBool",),
           VOID: ("TypeVoid",)}
FRAGCOORD = Op("builtin_var", VEC4, name="gl_FragCoord")
ITERATION = Op("builtin_var", I32, name="vgIteration")
FAILED = Op("builtin_var", BOOL, name="vgFailed")  # Only shaders with checks and loops have it.
CHECKS = "valid", "claim", "checked_count"


def text(value):
    data = value.encode() + b"\0"
    data += bytes(-len(data) % 4)
    return struct.unpack(f"<{len(data)//4}I", data)


def number(n):
    return Op("literal", I32, name=str(n))


def place_name(node):
    """A stable name for the storage that a node stands for."""
    if node.op == "input":
        return "vgVertex"
    return node.name if node.op == "builtin_var" else "v_" + node.name


def faces(image):
    """The second binding of the same layers, as one cube."""
    return Op("var", CUBE, name=image.name + ".cube")


def builtin(name, kind=I32):
    return Op("builtin_var", kind, name=name)


def binary(op, a, b):
    return Op(op, BOOL if op in ("<", "<=", ">", ">=", "==", "!=") else a.type, (a, b))


def element(array, index):
    return Op("load", array.type.element, (array, index))


def real(value):
    return Op("literal", F32, name=f"{value}.0")


def let(target, value):
    return Op("let", args=(target, value))


def assign(target, value):
    return Op("assign", args=(target, value))


def folded(node):
    """The value of a constant float or vector expression. Drivers may round it differently."""
    try:
        return constant(node)
    except (ArithmeticError, ValueError):
        return None


def reciprocal(divisor):
    """The factor that replaces a constant divisor. A device may flush a very small one to zero."""
    value = folded(Op("/", divisor.type, (real(1), divisor)))
    lanes = value if divisor.type in WIDTH else (value,)
    return value if value and all(abs(x) >= 2**-126 for x in lanes) else None


def simple(node):
    """Both sides of a conditional may run when neither can fault or touch memory."""
    return all((n.op in BINARY or n.op in UNARY or n.op in ("literal", "var", "global", "builtin_var", "member", "neg",
                                                            "select", "cast", "construct"))
               and not (n.type == I32 and n.op in ("/", "%", "cast", "construct")) for n in node.walk())


class Module:
    """One shader. Types and constants exist once, in the order of first use."""

    def __init__(self, program, abi, origin, model):
        self.records, self.abi, self.origin, self.model = program.records, abi, origin, model
        self.bound = 1
        self.known, self.strings, self.names, self.marks, self.globals = {}, [], [], {}, []
        self.functions, self.calls, self.interface = [], {}, []
        self.shared, self.places, self.exits = {}, {}, {}
        self.stored, self.samplers, self.capabilities = set(), {}, {1}
        self.matrices = set()  # Types whose columns need a stride in memory.
        self.code, self.locals = [], []
        self.block = self.site = self.line = self.reporter = None
        self.failing = set()  # Functions with checks.
        self.extended = self.new()
        self.group = GROUP_SIZE, 1

    def new(self):
        self.bound += 1
        return self.bound - 1

    def declare(self, op, *words, tag=None):
        key = op, words, tag
        if key not in self.known:
            self.known[key] = name = self.new()
            place = op.startswith("Constant")  # The type precedes the result.
            self.globals.append((op, *words[:place], name, *words[place:]))
        return self.known[key]

    def mark(self, *words):
        self.marks[words] = None

    def do(self, op, *words):
        site = self.site
        if site and self.line != (at := (site.file, site.line, site.column)):
            self.line = at
            if (file := ("String", at[0])) not in self.known:
                self.known[file] = self.new()
                self.strings.append(("String", self.known[file], *text(at[0])))
            self.code.append(("Line", self.known[file], *at[1:]))
        self.code.append((op, *words))
        if op in TERMINATORS:
            self.block = None

    def op(self, op, kind, *words):
        name = self.new()
        self.do(op, kind if isinstance(kind, int) else self.type(kind), name, *words)
        return name

    def label(self, name):
        self.code.append(("Label", name))
        self.block, self.line = name, None

    def type(self, kind, stored=False):
        """A record in a buffer carries offsets. A value of the same record does not."""
        if kind in SCALARS:
            return self.declare(*SCALARS[kind])
        if kind in LANES:
            return self.declare("TypeVector", self.type(I32 if kind in (IVEC2, IVEC3) else F32), LANES[kind])
        if kind == MAT4:
            matrix = self.declare("TypeMatrix", self.type(VEC4), 4)
            self.matrices.add(matrix)
            return matrix
        if kind == CUBE:
            return self.declare("TypeImage", self.type(F32), 3, 0, 0, 0, 1, 0)
        if kind.image:
            return self.image(kind.rank)
        fields = [self.type(t, stored) for t in self.records[kind.name].values()]
        return self.struct(fields, self.abi[kind].offsets if stored else ())

    def struct(self, fields, offsets, block=""):
        # Every block has a type of its own. NVIDIA loses writes to buffers that share one.
        name = self.declare("TypeStruct", *fields, tag=(offsets, block))
        if block:
            self.mark("Decorate", name, BLOCK)
        for i, offset in enumerate(offsets):
            self.mark("MemberDecorate", name, i, OFFSET, offset)
            if fields[i] in self.matrices:
                self.mark("MemberDecorate", name, i, COLUMNS)
                self.mark("MemberDecorate", name, i, COLUMN_STRIDE, 16)
        return name

    def varying(self, kind):
        """What a vertex hands to the fragments. Integers keep the value of the first vertex."""
        kinds = self.records.get(kind.name, {}).values()
        if I32 not in kinds:
            return self.type(kind)
        name = self.declare("TypeStruct", *map(self.type, kinds), tag=FLAT)
        self.mark("Decorate", name, BLOCK)  # Mesa reads the marks of members only in a block.
        for i, kind in enumerate(kinds):
            if kind == I32:
                self.mark("MemberDecorate", name, i, FLAT)
        return name

    def image(self, rank, use=1):
        """Two dimensions, perhaps layers. For sampling (1) or storage (2)."""
        return self.declare("TypeImage", self.type(F32), 1, 0, rank > 2, 0, use, 0)

    def constant(self, kind, value):
        if kind in WIDTH:
            return self.declare("ConstantComposite", self.type(kind), *(self.constant(F32, x) for x in value))
        word = c_float(value) if kind == F32 else c_int32(value)
        return self.declare("Constant", self.type(kind), int.from_bytes(bytes(word), "little"))

    def variable(self, kind, storage, label, *marks):
        """A module variable of an already declared type."""
        name = self.new()
        self.globals.append(("Variable", self.declare("TypePointer", storage, kind), name, storage))
        self.names.append(("Name", name, *text(label)))
        for mark in marks:
            self.mark("Decorate", name, *mark)
        self.interface.append(name)
        return name

    def share(self, label, kind, storage, *marks):
        """A module variable that every function finds by name."""
        self.shared[label] = self.variable(kind, storage, label, *marks), storage, ()

    def buffer(self, label, kind, binding, mode):
        layout = self.abi[kind]
        array = self.declare("TypeRuntimeArray", self.type(kind, True))
        if kind == MAT4:
            self.matrices.add(array)
        self.mark("Decorate", array, STRIDE, layout.align(layout.size))
        access = {"read_write": (), "write": ((WRITEONLY,),)}.get(mode, ((READONLY,),))
        name = self.variable(self.struct((array,), (0,), label), BUFFER, label, (SET, 0), (BINDING, binding), *access)
        self.shared[label] = name, BUFFER, (self.constant(I32, 0),)

    def picture(self, label, binding, kind=DEPTH, mode="read"):
        """The shader does not know the format of an image that it writes."""
        kind, access = self.type(kind), ()
        if mode != "read":
            kind, access = self.image(2, 2), ((WRITEONLY,),) if mode == "write" else ()
            self.stored.add(label)
            self.capabilities.update((56,) if access else (55, 56))
        self.share(label, kind, UNIFORM, (SET, 0), (BINDING, binding), *access)

    def push(self, storage, fields):
        """The values of a launch. A large block is a buffer instead of push constants."""
        kinds, offsets = [self.type(kind, True) for _, kind, _ in fields], tuple(offset for *_, offset in fields)
        marks = ((SET, 1), (BINDING, len(SAMPLERS)), (READONLY,)) if storage == BUFFER else ()
        name = self.variable(self.struct(kinds, offsets, "Args"), storage, "Args", *marks)
        for i, (label, *_) in enumerate(fields):
            self.shared[label] = name, storage, (self.constant(I32, i),)

    def array(self, kind, size):
        return self.declare("TypeArray", self.type(kind), self.constant(UINT, size))

    def input(self, name):
        name, _, axis = name.partition(".")
        kind = self.declare("TypeVector", self.type(UINT), 3)
        if name not in self.shared:
            self.share(name, kind, INPUT, (BUILTIN, INPUTS[name]))
        lanes = self.op("Load", kind, self.shared[name][0])
        return self.op("Bitcast", I32, self.op("CompositeExtract", UINT, lanes, int(axis == "y")))

    def local(self, label, kind):
        name = self.new()
        self.locals.append(("Variable", self.declare("TypePointer", FUNCTION, kind), name, FUNCTION))
        self.names.append(("Name", name, *text(label)))
        self.places[label] = name, FUNCTION, ()
        return name

    def let(self, target, value):
        self.do("Store", self.local(place_name(target), self.type(target.type)), value)

    def function(self, label, result, params, body):
        """Build one function while its caller is suspended."""
        outer = self.places, self.code, self.locals, self.block, self.site, self.line
        self.places, self.code, self.locals, self.site = self.shared.copy(), [], [], None
        kinds = [self.type(p.type) for p in params]
        kind, name = self.type(result), self.new()
        head = [("Function", kind, name, 0, self.declare("TypeFunction", kind, *kinds))]
        self.names.append(("Name", name, *text(label)))
        values = [self.new() for _ in params]
        head.extend(("FunctionParameter", kind, value) for kind, value in zip(kinds, values))
        self.label(self.new())
        for param, value in zip(params, values):
            self.let(param, value)
        body()
        if self.block:
            self.do("Return")
        entry, *rest = self.code
        self.functions.extend((*head, entry, *self.locals, *rest, ("FunctionEnd",)))
        self.places, self.code, self.locals, self.block, self.site, self.line = outer
        return name

    # Storage

    def locate(self, node):
        """The variable, storage class and subscripts of an expression that names storage."""
        if node.op == "instance":
            node = element(*node.args, builtin("gl_InstanceIndex"))
        if node.op == "load" and not node.args[0].type.image:
            variable, storage, path = self.places[place_name(node.args[0])]
            return variable, storage, (*path, self.value(node.args[1]))
        if node.op == "member" and (node.args[0].type not in WIDTH or len(node.name) == 1):
            place = self.locate(node.args[0])
            return place and (*place[:2], (*place[2], self.constant(I32, self.field(node))))
        named = node.op in ("var", "global", "builtin_var", "image", "input")
        return self.places.get(place_name(node)) if named else None

    def field(self, node):
        kind = node.args[0].type
        return self.lanes(node.name)[0] if kind in WIDTH else list(self.records[kind.name]).index(node.name)

    def lanes(self, name):
        group = next(g for g in ("xyzw", "rgba", "stpq") if set(name) <= set(g))
        return [group.index(c) for c in name]

    def pointer(self, kind, place):
        variable, storage, path = place
        if not path:
            return variable
        return self.op("AccessChain", self.declare("TypePointer", storage, kind), variable, *path)

    def read(self, kind, place):
        stored = place[1] in (BUFFER, PUSH)
        value = self.op("Load", self.type(kind, stored), self.pointer(self.type(kind, stored), place))
        return self.op("CopyLogical", kind, value) if stored and kind.name in self.records else value

    def write(self, target, value):
        """Find the target once, then evaluate the value. Components a swizzle omits stay untouched."""
        lanes = ()
        if target.op == "member" and target.args[0].type in WIDTH:
            lanes, target = self.lanes(target.name), target.args[0]
        kind, place, value = target.type, self.locate(target), self.value(value)
        stored = place[1] == BUFFER
        if lanes:
            for i, lane in enumerate(lanes):
                part = self.op("CompositeExtract", F32, value, i) if len(lanes) > 1 else value
                slot = *place[:2], (*place[2], self.constant(I32, lane))
                self.do("Store", self.pointer(self.type(F32), slot), part)
            return
        form = self.varying(kind) if place[1] == OUTPUT else self.type(kind, stored)
        if form != self.type(kind) and kind.name in self.records:
            value = self.op("CopyLogical", form, value)
        self.do("Store", self.pointer(form, place), value)

    def pixel(self, array, index, texel=None):
        """Read a pixel, or write one. Every format holds four components in the shader."""
        name = place_name(array)
        stored = name in self.stored
        kind = self.image(2, 2) if stored else self.type(array.type)
        source = self.op("Load", kind, self.places[name][0])
        width = WIDTH.get(array.type.element, 1)
        at = self.op("CompositeConstruct", IVEC3 if array.type.rank > 2 else IVEC2, *map(self.value, axes(index)[::-1]))
        if texel:
            value = self.value(texel)
            if width < 4:
                value = self.op("CompositeConstruct", VEC4, value, *[self.constant(F32, 0)] * (4 - width))
            return self.do("ImageWrite", source, at, value)
        if stored:
            value = self.op("ImageRead", VEC4, source, at)
        else:
            value = self.op("ImageFetch", VEC4, source, at, LOD, self.constant(I32, 0))
        return self.shorten(value, array.type.element)

    def shorten(self, value, kind):
        if kind == F32:
            return self.op("CompositeExtract", F32, value, 0)
        return value if kind == VEC4 else self.op("VectorShuffle", VEC2, value, value, 0, 1)

    # Expressions

    def value(self, node):
        op, args, kind = node.op, node.args, node.type
        if op == "word":
            return self.value(element(args[0], binary("-", Op("length", I32, args), number(1))))
        if op in ("device_length", "indirect"):
            return self.value(element(args[0], number(3)))
        if op == "builtin_var" and node.name.removesuffix(".y") in INPUTS:
            return self.input(node.name)
        if op == "load" and args[0].type.image:
            return self.pixel(*args)
        if op == "sample":
            return self.sample(node, *args)
        if place := self.locate(node):
            return self.read(kind, place)
        if (kind == F32 or kind in WIDTH) and (known := folded(node)) is not None:
            return self.constant(kind, known)
        if op == "literal" and kind == BOOL:
            return self.declare("ConstantTrue" if node.name == "true" else "ConstantFalse", self.type(kind))
        if op == "literal":
            return self.constant(kind, int(node.name) if kind == I32 else float(node.name.rstrip("fF")))
        if op == "length":
            return self.op("Bitcast", I32, self.op("ArrayLength", UINT, self.places[place_name(args[0])][0], 0))
        if op == "sequence":
            for stmt in node.body:
                self.statement(stmt)
            return self.value(args[0])
        if op == "select":
            test = self.value(args[0])
            if simple(args[1]) and simple(args[2]):
                return self.op("Select", kind, test, *map(self.value, args[1:]))
            return self.branch(test, *((lambda a=a: self.value(a)) for a in args[1:]), kind)
        if op in CHECKS:
            return self.checked(node)
        if op == "reserve":
            return self.exchange(self.locate(element(*args)), self.value(binary("+", ITERATION, number(1))))
        if op == "owned":
            slot = self.pointer(self.type(I32), self.locate(element(*args)))
            zero = self.constant(I32, 0)
            owner = self.op("AtomicIAdd", I32, slot, self.constant(UINT, 1), self.constant(UINT, 0), zero)
            return self.op("IEqual", BOOL, owner, self.value(binary("+", ITERATION, number(1))))
        if op == "range":
            total = args[0]
            for n in args[1:]:
                total = binary("*", total, n)
            return self.value(total)
        if op in BINARY and kind in WIDTH and args[0].type != MAT4:
            args = [a if a.type == kind else Op("construct", kind, (a,)) for a in args]
        if op == "/" and kind != I32 and (factor := reciprocal(args[1])):
            return self.op("FMul", kind, self.value(args[0]), self.constant(kind, factor))
        values = [self.value(a) for a in args]
        first = args[0].type if args else None
        if op == "neg":
            return self.op("SNegate" if kind == I32 else "FNegate", kind, *values)
        if op in UNARY:
            return self.op(UNARY[op], kind, *values)
        if op == "member":
            if first in WIDTH and len(node.name) > 1:
                return self.op("VectorShuffle", kind, *values * 2, *self.lanes(node.name))
            return self.op("CompositeExtract", kind, *values, self.field(node))
        if op == "%" and not node.name:
            # Vulkan leaves SRem and SMod undefined for negative operands.
            multiple = self.op("IMul", kind, values[1], self.op("SDiv", kind, *values))
            return self.op("ISub", kind, values[0], multiple)
        if op in BINARY:
            if first == MAT4:
                return self.op("MatrixTimesVector", kind, *values)
            return self.op(BINARY[op][first != I32], kind, *values)
        if op in ("cast", "construct"):
            return self.construct(kind, values, [a.type for a in args])
        if op == "call":
            return self.op("FunctionCall", kind, self.calls[node.name], *values)
        if op == "builtin" and node.name in BUILTINS:
            return self.op(BUILTINS[node.name], kind, *values)
        if op == "builtin" and node.name in EXTENDED:
            code = INTEGER[node.name] if first == I32 else ATAN2 if node.name == "atan" and args[1:] else EXTENDED[node.name]
            return self.op("ExtInst", kind, self.extended, code,
                           *(self.splat(v, a.type, first) for v, a in zip(values, args)))
        raise ValueError(f"No SPIR-V for {node.dump()}")

    def sample(self, node, image, at, *level):
        """Only fragments have derivatives. Elsewhere the first level is meant."""
        at = self.value(at)
        if image.op == "layer":
            image, layer = image.args
            at = self.op("CompositeConstruct", VEC3, at, self.op("ConvertSToF", F32, self.value(layer)))
        if node.name == "cube":
            image = faces(image)
        name = "nearest" if image.type == DEPTH else "tile" if node.name == "tile" else "sample"
        level = [self.value(x) for x in level] or ([] if self.model == FRAGMENT else [self.constant(F32, 0)])
        if name not in self.samplers:
            self.samplers[name] = self.variable(self.declare("TypeSampler"), UNIFORM, name, (SET, 1),
                                                (BINDING, SAMPLERS[name]))
        texels = self.op("Load", image.type, self.places[place_name(image)][0])
        sampler = self.op("Load", self.declare("TypeSampler"), self.samplers[name])
        source = self.op("SampledImage", self.declare("TypeSampledImage", self.type(image.type)), texels, sampler)
        if level:
            value = self.op("ImageSampleExplicitLod", VEC4, source, at, LOD, *level)
        else:
            value = self.op("ImageSampleImplicitLod", VEC4, source, at)
        return self.shorten(value, node.type)

    def outputs(self, value):
        """A struct has one field for each image. A single color without alpha is opaque."""
        fields = self.records.get(value.type.name)
        if not fields:
            if value.type == VEC3:
                value = Op("construct", VEC4, (value, Op("literal", F32, name="1.0")))
            return self.write(output(0, value.type), value)
        whole = self.value(value)
        for i, kind in enumerate(fields.values()):
            part = self.op("CompositeExtract", kind, whole, i)
            if kind == VEC3:
                part = self.op("CompositeConstruct", VEC4, part, self.constant(F32, 1))
            self.do("Store", self.places[output(i, kind).name][0], part)

    def splat(self, value, kind, target):
        if kind in LANES or target not in LANES:
            return value
        return self.op("CompositeConstruct", target, *[value] * LANES[target])

    def construct(self, kind, values, kinds):
        if kind.name in self.records:
            return self.op("CompositeConstruct", kind, *values)
        whole = kind in (I32, IVEC2)
        lane = I32 if whole else F32

        def convert(value, source):
            if source == BOOL:
                return self.op("Select", lane, value, self.constant(lane, 1), self.constant(lane, 0))
            if (source in (I32, IVEC2)) == whole:
                return value
            target = lane if source in (I32, F32) else IVEC2 if whole else VEC2
            return self.op("ConvertFToS" if whole else "ConvertSToF", target, value)

        values = [convert(v, k) for v, k in zip(values, kinds)]
        if len(values) > 1:
            return self.op("CompositeConstruct", kind, *values)
        return self.splat(values[0], kinds[0], kind)

    def exchange(self, place, value):
        """Store into a slot that still holds zero and return what it held."""
        once, relaxed = self.constant(UINT, 1), self.constant(UINT, 0)
        return self.op("AtomicCompareExchange", I32, self.pointer(self.type(I32), place), once, relaxed, relaxed,
                       value, self.constant(I32, 0))

    def checked(self, node):
        fault, *args = node.args
        if node.op == "valid":
            i, n = ([self.value(a) for a in axes(x)] for x in args[:2])
            inside, *others = [self.op("ULessThan", BOOL, a, b) for a, b in zip(i, n)]
            for other in others:
                inside = self.op("LogicalAnd", BOOL, inside, other)
            return self.report(inside, fault, 1, node.name, i, n)
        if node.op == "claim":
            old, i = self.value(args[0]), [self.value(a) for a in axes(args[1])]
            free = self.op("IEqual", BOOL, old, self.constant(I32, 0))
            mine = self.op("IEqual", BOOL, old, self.value(binary("+", ITERATION, number(1))))
            other = self.op("ISub", I32, old, self.constant(I32, 1))
            return self.report(self.op("LogicalOr", BOOL, free, mine), fault, 3, node.name, i, [other])
        # The limit of the device, or another length that must be equal.
        n, limit = self.value(args[0]), self.value(args[1] if args[1:] else element(fault, number(1)))
        test, kind = ("IEqual", 4) if args[1:] else ("ULessThanEqual", 2)
        fits = self.report(self.op(test, BOOL, n, limit), fault, kind, node.name, [n], [limit])
        return self.op("Select", I32, fits, n, self.constant(I32, 0))

    def report(self, test, fault, kind, site, i, n):
        """Only the first failure fills the record, in the order that Frames::check reads.

        An iteration goes on after a failure, with zeros. Its later failures no longer touch the shared buffer."""
        params = [Op("var", I32, name=name) for name in
                  ("kind", "site", "i0", "n0", "i1", "i2", "n1", "n2", "rank")]

        def body():
            kind, site, i0, n0, *rest = params
            iteration, row = self.origin
            words = (site, i0, n0, iteration, builtin("vgTicket"), row, *rest)
            place = self.locate(element(fault, number(0)))
            free = lambda old: self.op("IEqual", BOOL, old, self.constant(I32, 0))
            # Other iterations that fail only read. A long row of exchanges can outlast the watchdog of the driver.
            old = self.op("AtomicLoad", I32, self.pointer(self.type(I32), place), self.constant(UINT, 1),
                          self.constant(UINT, 0))
            self.branch(free(old), lambda: self.branch(free(self.exchange(place, self.value(kind))), lambda: [
                self.write(element(fault, number(k)), word) for k, word in enumerate(words, 2)]))

        def once():
            self.write(FAILED, Op("literal", BOOL, name="true"))
            body()

        def call():
            zero = self.constant(I32, 0)
            (i0, i1, i2), (n0, n1, n2) = ((*x, zero, zero)[:3] for x in (i, n))
            self.op("FunctionCall", VOID, self.reporter, self.constant(I32, kind), self.constant(I32, int(site)),
                    i0, n0, i1, i2, n1, n2, self.constant(I32, len(i)))
            if "break" in self.exits:  # A check leaves its own loop directly.
                self.do("Branch", self.exits["break"])

        if not self.reporter:
            self.reporter = self.function("vgReport", VOID, params, body if FAILED.name not in self.shared else
                                          lambda: self.branch(self.value(FAILED), None, once))
        self.branch(test, None, call)
        return test

    # Statements

    def branch(self, test, then, otherwise=None, kind=VOID):
        # No OpPhi for a record: the compiler of the NVIDIA driver crashes on one together with x - m*(x/m).
        record = kind.name in self.records and self.local("vgChoice", self.type(kind))
        end = self.new()
        arms = [(self.new(), arm) if arm else (end, None) for arm in (then, otherwise)]
        self.do("SelectionMerge", end, 0)
        self.do("BranchConditional", test, *(label for label, _ in arms))
        values, reached = [], not (then and otherwise)
        for label, arm in arms:
            if arm:
                self.label(label)
                values.extend((arm(), self.block))
                if self.block:
                    if record:
                        self.do("Store", record, values[-2])
                    self.do("Branch", end)
                    reached = True
        self.label(end)
        if not reached:
            self.do("Unreachable")
        if record:
            return self.op("Load", kind, record)
        if kind != VOID:
            return self.op("Phi", kind, *values)

    def region(self, body):
        outer, self.places = self.places, self.places.copy()
        for stmt in body:
            if self.block:  # Nothing runs after a return.
                self.statement(stmt)
        self.places = outer

    def statement(self, node):
        op, args = node.op, node.args
        self.site = node.site or self.site
        if op == "let":
            self.let(args[0], self.value(args[1]))
        elif op == "assign":
            self.write(*args)
        elif op == "store" and args[0].type.image:
            self.pixel(*args)
        elif op == "store":
            target = element(*args[:2])
            for field in filter(None, node.name.split(".")):
                target = member(target, field, self.records, None)
            self.write(target, args[2])
        elif op == "merge":
            slot = self.pointer(self.type(I32), self.locate(element(*args[:2])))
            self.op("AtomicIAdd", I32, slot, self.constant(UINT, 1), self.constant(UINT, 0), self.value(args[2]))
        elif op == "publish":
            *packets, n = args
            groups = Op("select", I32, (binary("==", n, number(0)), number(0), binary(
                "+", number(1), binary("/", binary("-", n, number(1)), number(GROUP_SIZE)))))
            for packet in packets:
                for i, v in enumerate((groups, number(1), number(1), n)):
                    self.write(element(packet, number(i)), v)
        elif op == "if":
            yes, no = branches(node)
            self.branch(self.value(args[0]), lambda: self.region(yes), (lambda: self.region(no)) if no else None)
        elif op in ("for", "while"):
            self.loop(node)
        elif op == "block":
            self.region(node.body)
        elif op in self.exits:
            self.do("Branch", self.exits[op])
        elif op == "return":
            self.do(*(("ReturnValue", self.value(args[0])) if args else ("Return",)))
        elif op == "emit":
            self.outputs(*args)
        elif op == "discard":
            self.do("Kill")
        elif op == "barrier":
            group = self.constant(UINT, 2)
            self.do("ControlBarrier", group, group, self.constant(UINT, 0x108))  # Acquire, release and group memory.
        else:
            self.value(node)

    def fails(self, *stmts):
        return any(n.op in CHECKS or n.op == "call" and n.name in self.failing for s in stmts for n in s.walk())

    def loop(self, node):
        """After a failed check no loop goes on or starts, because the zeros of the check may never end it."""
        outer, self.places = self.places, self.places.copy()
        start, test, step = node.args if node.op == "for" else (None, *node.args, None)
        if start:
            self.statement(start)
        # Lanes that wait for each other leave their loop together.
        if FAILED.name not in self.shared or any(n.op == "barrier" for n in node.walk()):
            self.repeat(test, step, node.body)
        else:
            self.branch(self.value(FAILED), None, lambda: self.repeat(test, step, node.body))
        self.places = outer

    def repeat(self, test, step, stmts):
        # The checks of inner loops and functions cannot leave this one.
        inner = FAILED.name in self.shared and any(n.op in ("call", "for", "while") and self.fails(n)
                                                   for part in filter(None, (test, step, *stmts)) for n in part.walk())
        head, check, body, again, end = (self.new() for _ in range(5))
        outside, self.exits = self.exits, {"break": end, "continue": again}
        self.do("Branch", head)
        self.label(head)
        self.do("LoopMerge", end, again, 0)
        self.do("Branch", check)
        self.label(check)
        go = self.value(test)
        if inner:
            go = self.op("LogicalAnd", BOOL, go, self.op("LogicalNot", BOOL, self.value(FAILED)))
        self.do("BranchConditional", go, body, end)
        self.label(body)
        self.region(step_first(stmts, step) if step else stmts)
        if step and self.block:
            self.statement(step)
        if self.block:
            self.do("Branch", again)
        self.label(again)
        self.do("Branch", head)
        self.label(end)
        self.exits = outside

    def finish(self, program, roots, body):
        """Add the entry point, after the helpers that its statements call."""
        functions = helpers(program, *roots)
        for name, fn in functions.items():
            if self.fails(*fn.body):
                self.failing.add(name)
        parts = *roots, *(s for fn in functions.values() for s in fn.body)
        if flagged := self.fails(*parts) and any(n.op in ("for", "while") for s in parts for n in s.walk()):
            self.share(FAILED.name, self.type(BOOL), PRIVATE)
        for name, fn in functions.items():
            self.calls[name] = self.function(name, fn.result, fn.params, lambda: self.region(fn.body))

        def start():
            if flagged:
                self.write(FAILED, Op("literal", BOOL, name="false"))
            body()

        main = self.function("main", VOID, (), start)
        modes = {VERTEX: (), FRAGMENT: ((7,),), COMPUTE: ((17, *self.group, 1),)}  # Upper left origin, local size.
        if "gl_FragDepth" in self.shared:
            modes[FRAGMENT] += (12,),  # The shader replaces the depth.
        elif not any(n.op == "discard" for s in roots for n in s.walk()):
            modes[FRAGMENT] += (9,),  # Hidden pixels are not shaded, although a fault report writes memory.
        head = [*(("Capability", n) for n in sorted(self.capabilities)),
                ("ExtInstImport", self.extended, *text("GLSL.std.450")), ("MemoryModel", 0, 1),
                ("EntryPoint", self.model, main, *text("main"), *self.interface),
                *(("ExecutionMode", main, *mode) for mode in modes[self.model])]
        words = [0x07230203, 0x00010500, 0, self.bound, 0]
        for op, *rest in (*head, *self.strings, *self.names, *self.marks, *self.globals, *self.functions):
            words.extend((len(rest) + 1 << 16 | CODES[op], *map(int, rest)))
        return struct.pack(f"<{len(words)}I", *words)


def reduction(loop, shared):
    index, count = loop.args[:2]
    dst, group, value = loop.body[-1].args
    kind = value.type
    lane, acc, step = builtin("lane"), builtin("acc", kind), builtin("step")
    identity = Op("literal", kind, name="0" if loop.name == "sum" else "-2147483648" if kind == I32 else "-1e999")

    def combine(x, y):
        return binary("+", x, y) if loop.name == "sum" else Op("builtin", kind, (x, y), "max")

    # Inactive lanes contribute the identity and reach every workgroup barrier.
    stride = binary("*", builtin("gl_NumWorkGroups"), number(GROUP_SIZE))
    merge = Op("store", args=(shared, lane, combine(element(shared, lane), element(shared, binary("+", lane, step)))))
    return (let(lane, builtin("gl_LocalInvocationID")), let(group, builtin("gl_WorkGroupID")), let(acc, identity),
            Op("for", args=(let(index, builtin("gl_GlobalInvocationID")), binary("<", index, count),
                            assign(index, binary("+", index, stride))),
               body=(assign(ITERATION, index), *loop.body[:-1], assign(acc, combine(acc, value)))),
            Op("store", args=(shared, lane, acc)), Op("barrier"),
            Op("for", args=(let(step, number(GROUP_SIZE // 2)), binary(">", step, number(0)),
                            assign(step, binary("/", step, number(2)))),
               body=(Op("if", args=(binary("<", lane, step),), body=(merge,)), Op("barrier"))),
            Op("if", args=(binary("==", lane, number(0)),),
               body=(Op("store", args=(dst, group, element(shared, number(0)))),)))


def scan(loop, shared):
    index, count = loop.args[:2]
    dst, _, value = loop.body[-1].args
    kind = value.type
    lane, size, step = map(builtin, ("lane", "size", "step"))
    item, delta = builtin("item", kind), builtin("delta", kind)
    zero = Op("literal", kind, name="0")
    before = Op("select", kind, (binary(">=", lane, step), element(shared, binary("-", lane, step)), zero))
    live = binary("<", index, size)
    return (let(lane, builtin("gl_LocalInvocationID")), let(size, count), let(index, builtin("gl_GlobalInvocationID")),
            let(item, zero),
            Op("if", args=(live,), body=(assign(ITERATION, index), *loop.body[:-1], assign(item, value))),
            Op("store", args=(shared, lane, item)), Op("barrier"),
            Op("for", args=(let(step, number(1)), binary("<", step, number(GROUP_SIZE)),
                            assign(step, binary("*", step, number(2)))),
               body=(let(delta, before), Op("barrier"),
                     Op("store", args=(shared, lane, binary("+", element(shared, lane), delta))), Op("barrier"))),
            Op("if", args=(live,), body=(Op("store", args=(dst, index, element(shared, lane))),)))


def prefetch_bounds(loop, access, records, abi):
    """The index, bound and chunk width of a loop that only reads small records."""
    if loop.op != "for" or loop.args[0].op != "let" or not (bounds := counted_range(loop)):
        return
    index, bound = bounds
    if bound.op != "length" or int(loop.args[0].args[1].name) != 0:
        return
    array, = bound.args
    kind = array.type.element
    if kind.name not in records or abi[kind].size > 32 or access.uses.get(array.name) != "read":
        return
    item = Op("load", kind, (array, index))
    nodes = [n for s in loop.body for n in s.walk()]
    if (nodes.count(item) < 2 or any(s.op not in ("let", "assign") for s in loop.body)
            or any(n.op in ("call", "valid", "select", "store") for n in nodes)):
        return
    return index, bound, 8  # At most 256 bytes per invocation.


def prefetch(module, loop, bounds):
    """Overlap independent record loads: whole chunks first, then the original loop for the tail."""
    index, bound, width = bounds
    array, = bound.args
    kind = array.type.element
    base, k, chunk = builtin("vgBase"), builtin("vgK"), builtin("vgChunk", Type("Array", kind))
    module.local("vgChunk", module.array(kind, width))
    body = tuple(substitute(s, {element(array, index): element(chunk, k)}) for s in loop.body)

    def each(*body):
        return Op("for", args=(let(k, number(0)), binary("<", k, number(width)), assign(k, binary("+", k, number(1)))),
                  body=body)

    fill = Op("store", args=(chunk, k, element(array, binary("+", base, k))))
    return Op("block", body=(
        let(base, number(0)),
        Op("while", args=(binary("<=", base, binary("-", bound, number(width))),),
           body=(each(fill), each(let(index, binary("+", base, k)), *body),
                 assign(base, binary("+", base, number(width))))),
        Op("for", args=(let(index, base), binary("<", index, bound), assign(index, binary("+", index, number(1)))),
           body=loop.body)))


def shader(program, model, rows, push, images, abi, origin=(ITERATION, number(-1))):
    """Bindings and push constant offsets come from the plan that the host code uses."""
    module = Module(program, abi, origin, model)
    for name, kind, mode, binding in rows:
        if kind.image:
            module.picture("v_" + name, binding, kind, mode)
        else:
            module.buffer("v_" + name, kind.element, binding, mode)
    for name, binding in images.items():
        if name.startswith("#"):
            module.picture(place_name(faces(Op("var", name=rows[int(name[1:])][0]))), binding, CUBE)
        else:
            module.picture("v_" + name, binding)
    if push[1]:
        module.push(*push)
    module.share("vgIteration", module.type(I32), PRIVATE)
    return module


def compute_shader(program, rows, loop, push, access, images, abi, tile):
    module = shader(program, COMPUTE, rows, push, images, abi)
    flat = unfold(loop)
    var, source = flat.args[:2]
    lane = builtin("gl_GlobalInvocationID")
    if loop.op in ("reduce", "scan"):
        kind = loop.body[-1].args[2].type
        shared = builtin("vgShared", Type("Array", kind))
        module.share("vgShared", module.array(kind, GROUP_SIZE), WORKGROUP)
        body = (scan if loop.op == "scan" else reduction)(loop, shared)
    elif loop.op == "vertices":
        vertices, index = builtin("vgVertices", Type("Array", var.type)), builtin("i")
        mode = access.uses[resource_name(source)]
        module.buffer("vgVertices", var.type, 0, mode)
        write = (Op("store", args=(vertices, index, var)),) if mode == "read_write" else ()
        body = (let(index, lane), assign(ITERATION, index), Op("if", args=(
            binary("<", index, Op("length", I32, (vertices,))),),
            body=(let(var, element(vertices, index)), *loop.body, *write)))
    elif tile:
        module.group = TILE
        (y, x), (height, width) = (a.args for a in loop.args)
        body = (let(x, lane), let(y, builtin("gl_GlobalInvocationID.y")),
                *(Op("if", args=(binary(">=", i, n),), body=(Op("return"),)) for i, n in ((x, width), (y, height))),
                let(var, binary("+", binary("*", y, width), x)), assign(ITERATION, var), *loop.body)
    else:
        bound = number(1) if loop.name == "serial" else source
        body = (let(var, lane), Op("if", args=(binary(">=", var, bound),), body=(Op("return"),)),
                assign(ITERATION, var), *flat.body)

    def main():
        module.site = loop.site
        for stmt in body:
            bounds = loop.op == "parallel" and prefetch_bounds(stmt, access, program.records, abi)
            module.statement(prefetch(module, stmt, bounds) if bounds else stmt)

    return module.finish(program, loop.body, main)


def vertex_shader(program, rows, loop, push, images, abi):
    """A fault names the vertex, and row -2 says so. Without a payload only depth is drawn."""
    module = shader(program, VERTEX, rows, push, images, abi, (ITERATION, number(-2)))
    export = loop.args[2]
    clip, *payload = export.args
    kind = loop.args[1].type.element
    index, vertices = builtin("gl_VertexIndex"), builtin("vgVertices", Type("Array", kind))
    module.buffer("vgVertices", kind, 0, "read")
    module.share("gl_VertexIndex", module.type(I32), INPUT, (BUILTIN, 42))
    if any(n.op == "instance" for n in export.walk()):
        module.share("gl_InstanceIndex", module.type(I32), INPUT, (BUILTIN, 43))
    outputs = [(builtin("gl_Position", VEC4), clip, (BUILTIN, 0))]
    outputs.extend((builtin("vgSurface", value.type), value, (LOCATION, 0)) for value in payload)
    for target, _, mark in outputs:
        module.share(target.name, module.varying(target.type), OUTPUT, mark)
    body = (assign(ITERATION, index), let(Op("input", kind), element(vertices, index)),
            *(assign(target, value) for target, value, _ in outputs))

    def main():
        module.site = loop.site
        module.region(body)

    return module.finish(program, (export,), main)


def output(i, kind):
    return builtin(f"vgOutput{i or ''}", kind)


def fragment_shader(program, rows, loop, push, images, abi):
    """A fault names the pixel. Only the report reads the position, because every read slows the shader down."""
    x, y = (Op("cast", I32, (member(FRAGCOORD, axis, None, None),)) for axis in "xy")
    module = shader(program, FRAGMENT, rows, push, images, abi, (x, y))
    var = loop.args[0]
    module.share("gl_FragCoord", module.type(VEC4), INPUT, (BUILTIN, 15))
    for i, target in enumerate(colors(loop)):
        kind = target.type.element or VEC4  # An implicit target has no element type.
        module.share(output(i, kind).name, module.type(kind), OUTPUT, (LOCATION, i))
    body = loop.body
    fields = module.records.get(var.type.name, {})
    if I32 not in (var.type, *fields.values()):
        module.share(place_name(var), module.type(var.type), INPUT, (LOCATION, 0))
    elif fields:
        # Only this record may say which members are not interpolated.
        surface = builtin("vgSurface", var.type)
        module.share("vgSurface", module.varying(var.type), INPUT, (LOCATION, 0))
        parts = tuple(member(surface, name, module.records, None) for name in fields)
        body = (let(var, Op("construct", var.type, parts)), *body)
    else:
        module.share(place_name(var), module.type(I32), INPUT, (LOCATION, 0), (FLAT,))

    def main():
        module.site = loop.site
        module.region(body)

    return module.finish(program, loop.body, main)


def load_shaders(program, loop, first, abi):
    """Fill every sample of the targets from their pixels, bound from `first` on."""
    vertex, index = shader(program, VERTEX, (), (PUSH, ()), {}, abi), builtin("gl_VertexIndex")
    vertex.share("gl_VertexIndex", vertex.type(I32), INPUT, (BUILTIN, 42))
    vertex.share("gl_Position", vertex.type(VEC4), OUTPUT, (BUILTIN, 0))
    # One triangle covers the image: (-1,-1), (3,-1), (-1,3).
    x, y = (Op("select", F32, (binary("==", index, number(i)), real(3), real(-1))) for i in (1, 2))
    corner = assign(builtin("gl_Position", VEC4), Op("construct", VEC4, (x, y, real(0), real(1))))

    fragment = shader(program, FRAGMENT, (), (PUSH, ()), {}, abi)
    fragment.share("gl_FragCoord", fragment.type(VEC4), INPUT, (BUILTIN, 15))
    at = Op("index", args=tuple(Op("cast", I32, (member(FRAGCOORD, axis, None, None),)) for axis in "yx"))
    body = []
    for i, image in enumerate(attachments(loop)):
        fragment.picture("v_" + image.name, first + i)
        kind = image.type.element
        if image.type == DEPTH:
            place = builtin("gl_FragDepth", kind)
            fragment.share(place.name, fragment.type(kind), OUTPUT, (BUILTIN, 22))
        else:
            place = output(i, kind)
            fragment.share(place.name, fragment.type(kind), OUTPUT, (LOCATION, i))
        body.append(assign(place, Op("load", kind, (image, at))))
    return (vertex.finish(program, (), lambda: vertex.region((corner,))),
            fragment.finish(program, (), lambda: fragment.region(body)))
