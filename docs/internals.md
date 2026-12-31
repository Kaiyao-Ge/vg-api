# Internals

[中文](internals.zh-CN.md)

This page is for people who want to read or change the source code of VG.

## From source code to program

```text
main.vg ──► compiler build/vg/vg ──┬─► app.*        CPU code, compiled by LLVM and linked for this system
  lib/*.vg                         ├─► *.spv        compute, vertex and fragment shader modules
                                   ├─► plan.txt     dispatch order, resource reads and writes, versions
                                   └─► globals.bin, meshes.bin
                                            │
prebuilt launcher (with the runtime) ───────┴─► executable + resources/
```

- **The compiler** (`compiler/`) is a C++20 program. Parsing, optimization and SPIR-V generation all take place in it. It passes the CPU code to the LLVM dynamic library as LLVM text.
- **The runtime** (`runtime/`) is compiled into the launcher in advance. It opens the program library, executes the dispatch plan, and manages GPU memory, data versions, synchronization, windows and errors.
- **The standard library** (`lib/`) is written mainly in VG and is compiled together with the user's program. A small amount of C++ implements image files, window input and file access.

`vg build` copies a launcher and puts the generated files into `resources/` next to it. The diagram shows a Vulkan program. A `native` build compiles the parallel loops into `app.*` alongside the host code and omits the shaders and Vulkan plan.

### Loading a program

LLVM emits position-independent code using the host target machine's data layout. The linker turns a temporary object file into `app.dll`, `app.so` or `app.dylib`. The operating system loads the library and handles relocations and exception unwinding. Standalone launchers and C++ hosts use the same internal descriptor, `vg_program`. They check its version and size before reading the target, interface and function tables. A C++ host checks the signatures of the exports and reachable external functions before it initializes the module.

These checks detect incompatible builds. VG relies on the operating system to recognize the file format. A truncated library that still loads can terminate the process when it accesses a missing page.

Two sessions can use the same library simultaneously. The first parameter of each compiled function points to the session's state, globals and function tables. Internal calls are direct. The host binds runtime services, standard library functions and user implementations once. After an error it replaces the temporary state and keeps the initialized globals and bindings. The library stays loaded until the last frame and its diagnostics have been released.

## Compilation steps

Follow `compile()` in [compiler/compile.cpp](https://github.com/Kaiyao-Ge/vg-api/blob/main/compiler/compile.cpp). `vg emit SOURCE --out FOLDER --after PLACE` stops at the chosen step and writes `FOLDER/PLACE.ir`.

| Place | After this step | Main files |
|---|---|---|
| `typed` | Parse the source and imports, resolve names, overloads and types, expand generics and bind the program | `lexer`, `parser`, `calls`, `vgtypes` |
| `access` | `checkProgram` finds reachable code, infers lengths, inlines scalar expressions and inserts GPU access checks where needed | `logical`, `domains`, `access` |
| `streams` | Lower stream operations, join compatible loops and omit unused array stores and draw attachments when safe | `streams`, `join`, `elements` |
| `logical` | `share` prepares serial integer sums and scans, preserves shared array values and checks draws and derivatives | `logical`, `versions`, `access` |
| `target` | `adapt` selects the target, binds eligible array arguments, checks result reuse and binds scalars and lengths. Vulkan also forwards values, splits collective operations into passes and plans partial updates | `targets`, `reuse`, `results`, `domains`, `forward`, `collectives`, `regions` |
| `plan` | `finalize` groups draws, checks parallel writes, selects loop versions, flattens indices and records bindings, schedules and guarded variants | `plan`, `versions`, `shapes`, `schedule`, `turns` |

`borrows.cpp` splits a composite record into ordinary fields in declaration order. A CPU array prefix stays a `Slice`. `flow.cpp` tracks the parameters it can reach through calls and conditionals. `versions.cpp` saves the coordinates of writable arguments and resolves the locations after evaluating the last argument. Kernels check indices against the local shape. Vulkan binds the parent buffer and adds an element offset after flattening the indices. The native target advances the base pointer. `runtime/frames.hpp` distinguishes results by root array, remaining rank and base. A write invalidates intersecting entries.

CPU arrays of composite records store one column per field after expansion. `ObjectField` selects a column in one row. A saved collection shares its table until the first write. Copying the columns can still share the underlying array contents. An observed array or prefix can retain its preceding version and a changed interval in local coordinates. `vg_needed` checks the version used by the previous call before narrowing a loop. The check leaves the interval available to other readers.

`shareValues` and `versionLoop` solve different problems. At `logical`, assigning an array to another variable can create two handles to one value. A subsequent write may require a private copy. At `plan`, `versionLoop` decides whether iterations need separate storage for old and new values within a single parallel loop. For example, every cell in a [pressure iteration](../examples/compute/pressure.vg) reads its neighbors from the previous round.

`reuse.cpp` follows known array bindings through CPU calls. The function keeps its parameters and each fixed binding has its own state. For simple loops that fill one-dimensional arrays, `results.cpp` can instead attach a record of input versions and scalars to each output value. `aot.cpp` queries the record after argument evaluation and entry checks. When `forward.cpp` moves a scalar to a device buffer, the dependency follows the version of the value in that buffer.

On Vulkan, `regions.cpp` propagates changes forward to the affected outputs, then works backwards to find which elements of a private temporary must be reconstructed. The writer publishes a bounded set of indirect commands. Each call selects the relevant command buffer. Consumers that miss a write recompute in full.

In `plan.txt` emitted by `codegen.cpp`, a trailing `=N` on a compute step refers to the pipeline of step N. The step kinds must match and their SPIR-V must be identical apart from debug names (`OpName`). Steps keep their own resource bindings, dependencies and diagnostics. The runtime service table has changed. Rebuild existing applications and C++ host modules with matching tools.

`compiler/schedule.cpp` analyzes two-dimensional loops using the original coordinates saved before flattening. It selects a traversal order and builds guards for native row kernels. On Vulkan it can change how a shader maps invocations to coordinates. See the [dispatch plan](cli.md#explain) for these decisions.

The text first lists types, source locations and nodes. An `@` number at the end of a node refers to a source location. Each line starting with `plan` describes a batch of work. The plan includes alternative batches, so counting those lines gives no reliable measure of the number of dispatches at run time.

After `plan`, `products()` builds the launch layout. `aot.cpp` emits `app.ll` for both targets. Vulkan also needs shader modules from `spirv.cpp` and the assets described above.

[`vg check`](cli.md#check) follows the `vg build` compilation steps and stops after `plan`. In `compiler/check.cpp`, `check()` calls `compile()` with `Place::Plan` and includes the plan in the JSON report when [`--plan`](cli.md#explain) is set. The [language server](editor.md) (`compiler/lsp.cpp`) answers navigation and completion requests from the incremental index in `compiler/index.cpp`. It runs `check()` in the background and discards results from obsolete revisions.

[compiler/ir.hpp](https://github.com/Kaiyao-Ge/vg-api/blob/main/compiler/ir.hpp) defines the intermediate representation shared by all six steps. A `Program` begins with typed functions, arrays and source locations. Later stages add the selected `target`, decisions in `reuse`, `results` and `reuseRejected`, and the batches in `plan`. Each `Batch` can refer to a faster variant, a loop schedule or a transposed matrix copy.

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
| `plan.hpp`, `schedule.hpp` | Read Vulkan batch descriptions and use each call’s actual resources to derive dependencies between submissions |
| `compute.cpp`, `rows.hpp` | Pool native host buffers, distribute contiguous rows among workers and synchronize between repeated steps |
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
