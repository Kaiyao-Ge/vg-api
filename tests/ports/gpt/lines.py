"""Count the lines of every implementation by purpose: lines.py [--functions]

Each cell is all lines / lines without blank lines and pure comments. A line belongs to the function, method, record or macro
it is in, or to the next one after it. The last column is the sum of the four columns that hold the same work in every version.
The drivers of the references keep the training loop in main, next to the modes for the checks, so main counts as comparison. Every line of a version counts once. The files are counted as they are, with lines of at
most 120 columns in VG. Of llm.c only the functions that the training step or its driver reaches are counted, and in the
CUDA version also the whole headers with its helpers. Frameworks, compilers, cuBLAS and drivers are not counted.
--functions lists the functions behind every number.
"""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import HERE, ROOT, UP, WORK  # noqa: E402

PURPOSES = ["model and forward", "backward", "optimizer", "data and control", "storage and device", "comparison and timing"]
M, B, O, D, S, T = PURPOSES
BACK = r"[Bb]ack(ward)?|geluSlope|crossentropy_softmax|softmax_autoregressive|bias_kernel|reduce_add"
MANUAL = [(BACK, B), ("adamw|update", O), ("^([Pp]arams|[Aa]ctivations|[Ll]ayout)$", S), ("", M)]
LLMC = [("random_|sample_mult|main", None), ("gpt2_update|adamw", O), ("checkpoint", D),
        ("fill_in|malloc|free|zero_grad|Tensors$|GPT2$", S), (BACK, B), ("", M)]
DRIVER = [("readAll|create|save|State|step|update", D), ("", T)]
EXAMPLE = ROOT/"examples/compute/gpt"
C = UP/"llm.c"
CUDA = WORK/"cuda"
VERSIONS = {
    "PyTorch": [(HERE/"reference.py", [("dump", T), ("update|moments", O), ("Block|GPT|^top", M),
                                       ("flat|fill|Run|batches|validate|generate", D), ("", T)])],
    "llm.c C": [(C/"train_gpt2.c", LLMC), (HERE/"reference.c", DRIVER)],
    "llm.c CUDA": [
        (CUDA/"train_gpt2.cu", [("gpt2_forward|gpt2_validate|GPT2Config", M), ("gpt2_backward", B),
                                ("gpt2_update|get_tensor_at_layer", O), ("build_from_checkpoint", D),
                                ("fill_in|malloc|allocate|init_common|gpt2_free|common_|GPT2$|TENSOR|Tensor", S), ("", None)]),
        (CUDA/"llmc/adamw.cuh", [("init_from", None), ("", O)]),
        (CUDA/"llmc/layernorm.cuh", [("residual_forward_kernel$|^residual_forward$", None), (BACK+"|__launch_bounds__", B), ("", M)]),
        *((CUDA/"llmc"/n, [(BACK, B), ("", M)]) for n in ("encoder.cuh", "matmul.cuh", "attention.cuh", "gelu.cuh", "fused_classifier.cuh")),
        *((CUDA/"llmc"/n, [("", S)]) for n in ("cuda_utils.cuh", "cuda_common.h", "cublas_common.h")),
        (HERE/"reference.cu", DRIVER)],
    "VG first": [(HERE/"first/gpt.vg", MANUAL), (HERE/"first/main.vg", [("", D)])],
    "VG runnable": [(HERE/"runnable/gpt.vg", MANUAL), (HERE/"runnable/main.vg", [("", D)])],
    "VG manual": [(HERE/"manual/gpt.vg", MANUAL), *((HERE/"manual"/n, [("", D)]) for n in ("files.vg", "main.vg")),
                  *((p, [("", T)]) for p in (HERE/"manual/check.vg", HERE/"measure/train.vg"))],
}
LIBRARY = [("layers.vg", MANUAL[:1]+[("adamw|update|Weights", O), ("", M)]), ("gpt.vg", MANUAL), ("data.vg", [("", D)]), ("main.vg", [("", D)])]
VERSIONS["VG library"] = [*((EXAMPLE/n, r) for n, r in LIBRARY), *((p, [("", T)]) for p in (HERE/"library/check.vg", HERE/"measure/library.vg"))]
VERSIONS["VG optimized"] = [((WORK/"exercise/optimized/library" if n == "layers.vg" else EXAMPLE)/n, r) for n, r in LIBRARY]


def units(path):
    """Yield the name and the line numbers of each top-level unit, in Python also of each method."""
    python = path.suffix == ".py"
    lines, name, depth, unit, opened, owner = path.read_text("utf8").splitlines(), None, 0, [], False, ""
    if python:
        for i, line in enumerate(lines):
            m = re.match(r"(    )?(class|def|@)\W*(\w*)", line)
            if m and not (unit and lines[unit[-1]].strip().startswith("@")) and unit:
                yield name or "top", unit
                name, unit = None, []
            if m and m[2] != "@":
                owner = m[1] and owner or m[3]
                name = owner if owner == m[3] else owner+"."+m[3]
            elif line and not line[0].isspace() and not m and name:
                yield name, unit
                name, unit = None, []
            unit.append(i)
    for i, line in enumerate([] if python else lines):
        start = line and not line[0].isspace() and not line.startswith(("//", "/*", "*", "}", ")"))
        if name is None and start and not line.startswith(("template", "import", "#include")):
            m = re.match(r"(?:struct|typedef struct|enum class|enum)\s*(\w*)", line) or re.search(r"(\w+)\s*\(", line)
            name = (m[1] if m else "") or "top"
        unit.append(i)
        code = re.sub(r'//.*|"(\\.|[^"\\])*"|\'.\'', "", line)
        depth += code.count("{")-code.count("}")
        opened |= "{" in code
        if name and depth == 0 and (opened or line.startswith("#") and not line.endswith("\\") or code.rstrip().endswith(";")):
            m = re.match(r"\}\s*(\w+);", line)
            yield m[1] if m else name, unit
            name, unit, opened = None, [], False
    if unit:
        yield name or "top", unit


def marks(path):
    """Say for each line of a file if it holds code."""
    python = path.suffix == ".py"
    comment = text = False
    for line in path.read_text("utf8").splitlines():
        s = line.strip()
        quotes = python and (text or s.startswith('"""')) and s.count('"""')
        comment |= s.startswith("/*")
        yield bool(s) and not comment and not text and not quotes and not s.startswith("#" if python else "//")
        text ^= quotes == 1
        comment &= "*/" not in s


def main():
    print(f"{'':14}"+"".join(f"{p:>23}" for p in PURPOSES)+f"{'the first three+storage':>25}")
    for version, files in VERSIONS.items():
        total = {p: [0, 0, []] for p in PURPOSES}
        for path, rules in files:
            code = list(marks(path))
            for name, lines in units(path):
                purpose = next(p for pattern, p in rules if re.search(pattern, name))
                if purpose:
                    t = total[purpose]
                    t[0] += len(lines)
                    t[1] += sum(code[i] for i in lines)
                    t[2].append(f"{path.name}:{name}")
        cells = [total[p][:2] for p in PURPOSES]
        cells.append([sum(total[p][i] for p in (M, B, O, S)) for i in (0, 1)])
        print(f"{version:14}"+"".join(f"{f'{a} / {b}':>23}" for a, b in cells))
        if "--functions" in sys.argv:
            for p in PURPOSES:
                print(f"    {p} ({len(total[p][2])}): {', '.join(total[p][2])}")


if __name__ == "__main__":
    main()
