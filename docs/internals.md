# Internals

[中文](internals.zh-CN.md)

This page is for people who want to read or change the source code of VG.

## From source code to program

```text
main.vg ──► compiler build/vg/vg ──┬─► app.*        CPU code, compiled by LLVM and linked for this system
  lib/*.vg                         ├─► *.spv        a SPIR-V module for each compute loop and draw
                                   ├─► plan.txt     dispatch order, resource reads and writes, versions
                                   └─► globals.bin, meshes.bin
                                            │
prebuilt launcher (with the runtime) ───────┴─► executable + resources/
```

- **The compiler** (`compiler/`) is a C++20 program. Parsing, optimization and SPIR-V generation all take place in it. It passes the CPU code to the LLVM dynamic library as LLVM text.
- **The runtime** (`runtime/`) is compiled into the launcher in advance. It opens the program library, executes the dispatch plan, and manages GPU memory, data versions, synchronization, windows and errors.
- **The standard library** (`lib/`) is written mainly in VG and is compiled together with the user's program. A small amount of C++ implements image files, window input and file access.

`vg build` copies a launcher and puts the generated files into `resources/` next to it.

### Loading a program

LLVM emits position-independent code using the host target machine's data layout. The linker turns a temporary object file into `app.dll`, `app.so` or `app.dylib`. The operating system loads the library and handles relocations and exception unwinding. Standalone launchers and C++ hosts use the same internal descriptor, `vg_program`. They check its version and size before reading the target, interface and function tables. A C++ host checks the signatures of the exports and reachable external functions before it initializes the module.

These checks detect incompatible builds. VG relies on the operating system to recognize the file format. A truncated library that still loads can terminate the process when it accesses a missing page.

Two sessions can use the same library simultaneously. The first parameter of each compiled function points to the session's state, globals and function tables. Internal calls are direct. The host binds runtime services, standard library functions and user implementations once. After an error it replaces the temporary state and keeps the initialized globals and bindings. The library stays loaded until the last frame and its diagnostics have been released.

## Compilation steps

`vg emit SOURCE --out FOLDER --after PLACE` stops after one of these steps and writes the program as text:

| Place | After this step | Main files |
|---|---|---|
| `typed` | Names, overloads and types are resolved, and generic functions are expanded | `lexer`, `parser`, `calls`, `vgtypes` |
| `access` | The ranges that array parameters read and write, lengths, capacities and bounds checks are determined | `flow`, `borrows`, `access` |
| `streams` | Every `map`, `filter` and loop that can be fused is fused | `streams`, `collectives`, `elements` |
| `logical` | The target-independent program is complete. The targets diverge from here | `domains`, `disjoint`, `versions`, `logical` |
| `target` | Storage and the way scalars are passed are decided for the target | `targets`, `reuse`, `regions`, `forward`, `host`, `shapes` |
| `plan` | Decide dispatch and draw order, array versions, write conflict checks, bindings, loop schedules and matrix copy variants | `plan`, `schedule`, `turns`, `codegen` |

`elements.cpp` follows calls to find readers of arrays and draw attachments. Before scans are split, `reuse.cpp` identifies reusable computations and their inputs and outputs, and records reasons for rejection. After splitting, `regions.cpp` generates indirect commands for conditional dispatch and partial updates on Vulkan. `aot.cpp` tracks each result across CPU stores and GPU calls as they execute.

`compiler/schedule.cpp` analyzes two-dimensional loops using their coordinates before flattening. It selects a traversal order and builds guards for native row kernels. On Vulkan it can change how a shader maps invocations to coordinates. See the [dispatch plan](cli.md#explain) for these decisions.

The text first lists the types, the source locations and the nodes, then the parts of the program. The number after `@` at the end of a node refers to a source location. Each line that starts with `plan` is a batch: one or more loops or draws that are executed together.

Finally, `aot` writes the CPU code and `spirv` writes the shaders.

[`vg check`](cli.md#check) follows the `vg build` compilation steps and stops after `plan`. In `compiler/check.cpp`, `check()` calls `compile()` with `Place::Plan` and includes the plan in the JSON report when [`--plan`](cli.md#explain) is set. The [language server](editor.md) (`compiler/lsp.cpp`) answers navigation and completion requests from the incremental index in `compiler/index.cpp`. It runs `check()` in the background and discards results from obsolete revisions.

The intermediate representation (`ir.hpp`) describes only typed computation. It is independent of the target language, resource slots and devices. Compute and graphics use the same representation of loops. They differ in the execution domain.

## Design principles

- Features that are specific to graphics or compute are written in the standard library where possible. The compiler generates the parallel code for `map`, `filter`, `sum`, `max` and `scan`. `exclusive`, instanced drawing, cameras and shadows are VG functions in the standard library. `scatterAdd` lies between the two: its loop is written in the standard library, and the compiler recognizes it by name and provides the operation that combines duplicate keys.
- Arrays are values. Copying, updating in place, switching to new storage and synchronizing are decisions of the compiler and the runtime. They do not affect the result.
- The checks of accesses that the compiler can prove safe are removed at compile time. The others are performed at run time.
- Errors are reported before results become visible.

## Runtime

| File | Contents |
|---|---|
| `device`, `queue`, `frames` | Vulkan device, submissions, timeline semaphores, resources of each frame |
| `arrays` | Allocation, reuse, versions and CPU access of arrays |
| `images`, `pipelines`, `launch`, `render` | Images, pipelines, dispatches and draws |
| `runtime/schedule.hpp`, `plan` | Read `plan.txt` and execute its steps |
| `rows.hpp` | Assign contiguous rows to native threads and synchronize them between steps |
| `diagnostics` | Collect errors on the GPU and locate them in the source code |
| `vk` | Load the Vulkan library |
| `window`, `presenter` | Win32, X11 and AppKit windows, display, headless output |
| `platform`, `program`, `aot` | Open the program library, check its descriptor and provide runtime services |
| `session`, `native` | Interface of C++ modules, interface of `extern cpu` functions |

The launcher of the `native` target does not use Vulkan. The launcher of `vulkan` loads it when it opens the GPU.

## Directories

| Directory | Contents |
|---|---|
| `compiler/`, `runtime/`, `lib/` | Compiler, runtime, standard library |
| `CMakeLists.txt` | Builds VG and provides `vg_add_module` for C++ projects |
| `docs/` | This documentation |
| `editors/vscode/` | VS Code extension that starts `vg lsp` |
| `examples/` | [Examples](../examples/README.md) in three groups: compute, graphics and simulation |
| `tests/` | Tests, reference implementations, and the programs for comparison in `bench/` and `ports/` |
| `assets/` | Pictures for the examples and screenshots for the documentation |
| `build/` | Build results, not under version control |
