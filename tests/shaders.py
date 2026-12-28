"""Read what a SPIR-V module does, without a disassembler, and what the CPU functions do."""
import re
import struct

from .tools import HERE

NAMES = {int(code): name for name, code in re.findall(r'{"([A-Z]\w+)", (\d+)}',
                                                      (HERE / "compiler/spirv.cpp").read_text(encoding="utf8"))}
GROUP_SIZE = 128
READONLY, WRITEONLY, LOCATION, BINDING = 24, 25, 30, 33


def instructions(module):
    words = struct.unpack(f"<{len(module)//4}I", module)
    at, result = 5, []
    while at < len(words):
        size = words[at] >> 16
        result.append((NAMES[words[at] & 0xffff], words[at+1:at+size]))
        at += size
    return result


def opcodes(module):
    return [op for op, _ in instructions(module)]


def steps(module):
    """Returns the arithmetic instructions in order. A one-line function is expanded, so its call does not appear."""
    return [op for op in opcodes(module) if op in ("FAdd", "FMul", "ConvertSToF", "CompositeConstruct")]


def labels(module):
    """Returns the names of functions and variables by their ids."""
    return {args[0]: struct.pack(f"<{len(args)-1}I", *args[1:]).rstrip(b"\0").decode().removeprefix("vg_fn_")
            for op, args in instructions(module) if op == "Name"}


def names(module):
    return set(labels(module).values())


def operand(module, name, position):
    """Returns one operand of every instruction `name`, as its name, its constant or the type it points to."""
    code, known = instructions(module), labels(module)
    known.update((args[1], args[2]) for op, args in code if op == "Constant")
    known.update((args[0], op) for op, args in code if op.startswith("Type"))
    known.update((args[0], known[args[2]]) for op, args in code if op == "TypePointer")
    return [known.get(args[position]) for op, args in code if op == name]


def calls(module):
    return operand(module, "FunctionCall", 2)


def marked(module, decoration):
    """The variables with this decoration."""
    known = labels(module)
    return [known[args[0]] for op, args in instructions(module)
            if op == "Decorate" and args[1] == decoration and args[0] in known]


def host_body(host, function):
    return re.search(rf'(?ms)^define [^\n]*@"fn\.{function}"\(.*?^}}', host)[0]


def host_calls(host, function):
    """Returns the functions that this CPU function calls, without the prefix vg_ of runtime functions."""
    return re.findall(r'call [^@%\n]*[@%]"(?:vg_)?([\w.]+)"', host_body(host, function))


def indirect(host, function):
    """Returns the number of launches whose size comes from the GPU."""
    launches = re.findall(r'call void %"vg_launch".*', host_body(host, function))
    return sum("i8* null, i8* null" not in line for line in launches)
