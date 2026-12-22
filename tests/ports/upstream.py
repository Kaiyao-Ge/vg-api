"""Pin originals outside the tree. No downloads during the normal test run."""
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "build/stage15"
UP = WORK / "upstream"
CUDA = "https://raw.githubusercontent.com/NVIDIA/cuda-samples/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/"
MG = "https://raw.githubusercontent.com/karpathy/micrograd/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/"
TECH = CUDA + "cpp/2_Concepts_and_Techniques/"
FILES = {
    "matrixMul.cu": (CUDA+"cpp/0_Introduction/matrixMul/matrixMul.cu", "3d2b766f5af14cefb097188baa2d73b00ca0e02254ca9946d6811106d92662e0"),
    "histogram256.cu": (TECH+"histogram/histogram256.cu", "c09a3e29dd44dfa7f6238fc5d4803266325ef9123c9c2ed1cd44367aefdbf490"),
    "histogram_common.h": (TECH+"histogram/histogram_common.h", "3b2cc12f357bd80135cab0eb19b404fd3f6ba1a0ee29890602aa4f2e905c76a8"),
    "reduction_kernel.cu": (TECH+"reduction/reduction_kernel.cu", "c9ac9a9a424726522dd616fa24d58e6f0919ac95dd746a233d5fb857bffffde9"),
    "engine.py": (MG+"micrograd/engine.py", "95f19fa3734458d868e067d770f0773027763a2f654900bfbc1df8c5413acf84"),
    "nn.py": (MG+"micrograd/nn.py", "f54453501abc4fd38ae724a8b378d6a5d23bfdd0a49c77e619b95f86ad16594d"),
    "test_engine.py": (MG+"test/test_engine.py", "27142177f5badd0f3aa0ae1a78ae91b0017cd08d9e44a3e0f774142c0f53d531"),
}


def read(name, fetch=False):
    path = UP / name
    url, digest = FILES[name]
    if not path.exists() and fetch:
        with urllib.request.urlopen(url, timeout=30) as f:
            data = f.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected upstream content: " + name)
    if not path.exists():
        path.write_bytes(data)
    return data.decode("utf8")


def prepare(fetch):
    UP.mkdir(parents=True, exist_ok=True)
    sources = {f: read(f, fetch) for f in FILES}
    # Remove the sample UI, command-line flags and SDK helper dependencies only.
    m = sources["matrixMul.cu"]
    h = sources["histogram256.cu"]
    r = sources["reduction_kernel.cu"]
    (UP/"originals.cuh").write_text(
        r[:r.index('extern "C" bool isPow2')] + "#endif\n" +
        h[:h.index("// Host interface")].replace("#include <helper_cuda.h>", "") +
        m[:m.index("*/")+2] + "\n" +
        m[m.index("template <int BLOCK_SIZE>"):m.index("void ConstantInit")],
        encoding="utf8")
    for name in ("matrixMul.cu", "histogram256.cu", "reduction_kernel.cu", "engine.py", "nn.py"):
        print(name, "verified")


if __name__ == "__main__":
    prepare("--fetch" in sys.argv)
