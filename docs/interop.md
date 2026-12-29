# Calling C and C++, and being called

[中文](interop.zh-CN.md)

A VG program can call C and C++ functions, and a C++ project can call VG functions. VG generates the binding code for both directions.

## Calling C or C++ from VG

Save the following program as `scale.vg`. The `extern cpu` declaration gives VG the signature of the function implemented in C.

```cpp
extern cpu void twice(inout Array<int> a);
cpu void main() {
    Array<int> values(1);
    values[0] = 21;
    twice(values);
    print(values[0]);
}
```

Implement it in `scale.c`. The compiler generates `vg_native.h` from the declaration:

```c
#include "vg_native.h"
int32_t vg_ext_twice(vg_context* ctx, int32_t* a, int32_t n) {
    (void)ctx;
    for (int32_t i = 0; i < n; ++i) a[i] *= 2;
    return 0;
}
```

```powershell
.\vg run scale.vg --native scale.c --target native
```

The result is `42`. The `--native scale.c` option adds the C source file. The independent `--target native` option selects CPU execution for VG loops. `run` and `build` use a C compiler for C sources and VG’s support code, and a C++ compiler to link the shared library. Set `CC` and `CXX` to select compilers that accept GCC options. C++ sources require C++20.

| VG parameter | What the C function receives |
|---|---|
| `int`, `float` | `int32_t`, `float` |
| `string` | NUL-terminated UTF-8 `const char*` |
| `in Array<T>` | Read-only pointer and length |
| `out Array<T>` | Writable pointer and length, with the contents set to zero |
| `inout Array<T>` | Writable pointer and length, with the current contents |

- The C function returns a status code. 0 means success. `return vg_error(ctx, "reason");` ends the VG program with `E0301`, and the arrays are not changed.
- The return value of the VG function is written through the last pointer parameter.
- The pointers are valid only during this call. The function must not keep the pointers and must not throw C++ exceptions.
- Write a C++ implementation inside `extern "C"`.

For the complete rules, see [section 9 of the specification](spec.zh-CN.md#s9) (in Chinese).

<a id="abi"></a>
### Checking a native implementation

```powershell
.\vg emit scale.vg --abi --out build/headers
.\vg check scale.vg --native scale.c
```

`emit --abi` only collects declarations. It works on an interface file with no `main`. It replaces two files under `--out`. The header `vg_native.h` declares every `extern cpu` in the file and its imports. The list `vg_native.def` has one `VG_NATIVE(symbol)` per declaration. Standard library names start with `vg_lib_`, user names with `vg_ext_`. The launchers use this list to register their services. An ordinary module still generates its own header for the selected exports and their dependencies.

`check` requires a program entry or `--export`. With `--native`, it also runs the C compiler for `.c` files or the C++ compiler for other source files with `-fsyntax-only`. All three commands accepting `--native` force the generated header into each source file. Older implementations that omitted the header may now report errors, for example when the first parameter is `void*` instead of `vg_context*`.

This check catches conflicting declarations. A C++ function with different parameter types can be a separate overload if you omit `extern "C"`. Missing definitions and duplicates across files can pass a syntax check. Use `build` to verify the link.

## Calling VG from C++

The following example updates an array with VG, and prepares the input and reads the result with C++. `field.vg`:

```cpp
gpu void warm(Array<float>& field, float amount) {
    parallel for (int i : range(field.length())) field[i] += amount;
}
gpu float total(Array<float> field) { return sum(field); }
cpu float average(Array<float> field) { return total(field) / field.length(); }
```

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.25)
project(app LANGUAGES CXX)
add_subdirectory("${VG_ROOT}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app field.vg warm average)
```

`main.cpp`:

```cpp
#include "vg_module.hpp"

int main() {
    vg::run({}, [](vg::Module& sim) {
        std::vector<float> field{1, 2, 3};
        sim.warm(field, 10);
        std::cout << sim.average(field) << '\n';
    });
}
```

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVG_ROOT=D:/vg
cmake --build build
.\build\app.exe
```

The result is `12`. `VG_ROOT` is a VG repository that is already [built](install.md#compiling-from-source). The downloaded version cannot replace it, because it does not contain the CMake files and the C++ sources of the runtime. Add `-DVG_TARGET=native` to run the same module on the CPU. You can compile the host program with GCC, MSVC or Apple Clang. On Linux or a [development Mac](install.md#macos), set `VG_ROOT` to your local repository path and run `./build/app`. For a window, call `vg::run` on the main thread.

### Parameters and return values

- An exported function can be a `cpu` function or a `gpu void` entry point. The parameters are `int`, `float` and one-dimensional arrays of them. The return value is a scalar or `void`.
- Pass arrays as `std::vector` or `std::span`. Read-only parameters accept constants. Writable parameters are written back before the function returns.
- An array must not be empty. The same array can be a read-only argument and one writable argument at the same time. The read-only side keeps the contents from before the call. Ranges that overlap partially are an error.
- When VG reports an error, it throws `std::runtime_error`. After you catch it, you can continue to use the same module. A failed call leaves writable host spans unchanged. Earlier changes to VG globals and external side effects can persist.

### Keeping arrays across calls

An ordinary array is passed to VG in every call. If you use the same data several times, keep it in VG:

```cpp
auto field = sim.array(input);              // copies once
for (int i = 0; i < 100; ++i) sim.warm(field, 1);
std::vector<float> result = sim.values(field);  // reads back
```

`sim.array<float>(n)` creates `n` zeros. Each `vg::run` initializes its own globals. Two active sessions can call the same module in turn, but a resident array belongs to the session that created it.

### Options

The first parameter of `vg::run` is `vg::Options`:

| Field | Effect |
|---|---|
| `device` | Part of the name of a Vulkan device |
| `storage` | Where arrays are stored. The default is `"mapped"`, see [Performance and storage](performance.md#where-arrays-are-stored) |
| `mode` | `vg::Mode::Compute`, `Offscreen` or `Window` |
| `frames`, `width`, `height` | Maximum number of frames, window size |
| `report` | If true, prints statistics at the end |
| `onImage` | Receives the width, height and pixels of the last frame when headless drawing ends |

If the module needs to draw, call the exported drawing function in `while (sim.nextFrame())`. [thermal](https://github.com/Kaiyao-Ge/vg-api/blob/main/examples/simulation/thermal/main.cpp) is a complete project with drawing, a command line and file output.

### Notes

- `vg_add_module` uses the compiler in `build/vg/`, so build VG first.
- At run time, the program reads `<target name>.vg/` in the build folder. Keep the program library and data together there. Before starting the host again, you can replace the module with one built for the same target and with the same exported and reachable external signatures. Rebuild the host if the interface changes.
- The C++ project defines `extern cpu` functions directly. For their signatures, see the generated `vg_native.h`.
- One CMake target uses one module. A module can import several `.vg` files.
