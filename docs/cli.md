# Command line

[中文](cli.zh-CN.md)

`vg` compiles and runs `.vg` files. Write `.\vg` in PowerShell on Windows, and `./vg` on Linux, in WSL and on macOS. Without arguments, it shows help.

| Command | Effect |
|---|---|
| `vg run SOURCE [OPTION]... [-- ARGUMENT...]` | Compiles and runs. The arguments after `--` are passed to the program |
| `vg build SOURCE [OPTION]...` | Compiles to a standalone program and prints the path of the executable file |
| `vg check FILE...\|DIR [OPTION]...` | [Checks each entry and its imports](#check). By default it writes no files |
| `vg lsp` | Starts the [language server](editor.md) on standard input and output |
| `vg module SOURCE --export FUNCTION... --out FOLDER` | Generates a module that a C++ program can call, see [Calling C and C++, and being called](interop.md) |
| `vg emit SOURCE --out FOLDER [OPTION]...` | Writes everything that the compiler produces, for inspection and testing |
| `vg --version` | Prints the version |

## Compiler options

| Option | Applies to | Effect |
|---|---|---|
| `--target vulkan\|native` | All commands | Where `gpu` functions run. The default is `vulkan` |
| `--out FOLDER` | `run`, `build`, `module`, `emit` | Output location. By default, `run` and `build` use `dist/<target>/<source file name without extension>/` in the VG directory |
| `--native FILE` | `run`, `build`, `check` | Adds C or C++ source implementing `extern cpu` functions. Repeat for multiple files. With `check`, checks each file without linking |
| `--abi` | `emit` | Writes the [C prototypes and symbol list](interop.md#abi) for all `extern cpu` declarations in the source and its imports |
| `--dump-plan` | `run`, `build` | Lists each dispatch's source location, reads, writes, scheduling and storage decisions |
| `--export FUNCTION...` | `module`, `emit`, `check` | Functions that can be called from C++ |
| `--json` | `check` | Writes a single JSON report to standard output |
| `--plan` | `check` | Adds the [static dispatch plan](#explain) to the report. Implies `--json` |
| `--after PLACE` | `emit` | Stops at `typed`, `access`, `streams`, `logical`, `target` or `plan` and writes the text |
| `--no-fuse` | `emit` | Does not fuse loops or merge draws |
| `--reference` | `emit` | Computes integer sums and scans with the sequential definitions in the library, and also keeps the bounds checks of accesses that can be proved safe |

<a id="check"></a>
## Checking programs

Pass the entry file to `vg check`. VG follows its imports. If you edit a shared file, check all the programs that import it by naming the entries or their directory.

```powershell
.\vg check examples/simulation/thermal/main.vg
.\vg check examples/simulation/thermal/main.vg examples/simulation/thermal/viewer.vg --json
.\vg check examples/simulation/thermal
```

Both `main.vg` and `viewer.vg` import `simulation.vg`, but each defines its own `afterFrame`. VG checks them separately. Try adding `--target native` to the last command. `main.vg` passes. For `viewer.vg`, VG reports [E0102](errors.md#e0102-the-target-does-not-support-a-feature-that-is-used) in `plate.vg`, where `display` uses graphics.

VG searches directories recursively for `.vg` files with a `cpu` main function or top-level parallel loops, including untracked files. It skips `.git`, `build`, `dist`, `node_modules` and `archive` subdirectories, checks each resolved path once and reports lexical errors that prevent classification.

For a module called from C++, name the source file before `--export` and list the functions to check.

```powershell
.\vg check examples/simulation/thermal/plate.vg --target native --export measure advance
```

`check` runs the same passes as `build` through dispatch planning, including type, access and target checks. It does not load LLVM, link external definitions, check packaged assets or run the program. It reports the first error per entry and continues with the others. A failed check returns 1, including a directory with no entries.

Only `check --native FILE` invokes an external compiler. For each entry that passes the VG checks, VG generates a temporary header, checks the supplied C or C++ files against it, then removes the header. The compiler writes its diagnostics to standard error. With `--json`, VG reports the failing file and compiler error without interpreting the compiler's output. The `files` list tracks VG sources.

In JSON reports (`version` 1), `ok` covers all `entries` for the `requestedTarget` and `exports`. Each entry lists its `source`, the `files` read or requested, the selected `target` (null on failure) and `diagnostics`. A diagnostic gives a `code`, `message`, absolute `path`, `line`, `column` and exclusive `endColumn`. Lines and Unicode code points count from 1. With no source token, the range is empty. Command usage errors still go to standard error.

<a id="explain"></a>
## Explain a dispatch plan

Use `vg check FILE --plan` to inspect dispatches without building the program. There is no separate `vg explain` command. The JSON report includes a `plan` for each entry that passes. In PowerShell, inspect the array versions in the first batch of the [pressure example](../examples/compute/pressure.vg).

```powershell
$report = .\vg check examples/compute/pressure.vg --plan | ConvertFrom-Json
$report.entries[0].plan[0].versions
```

```text
input output   policy
----- ------   ------
p     vgNext_p overwrite
```

Follow `loops[0].site` in this batch back to the loop in `relax`. Each cell reads its neighbors' old pressures. The `arrays` list shows reads from `p` and writes to `vgNext_p`. The loop fills the new array, so VG can skip copying the old contents first.

| `policy` | Decision |
|---|---|
| `overwrite` | Full coverage, so no whole-array copy is needed. Individual lanes may still copy old elements |
| `preserve` | Copy the old contents before the dispatch |
| `conditional` | Compare extents at run time and copy unless the dispatch covers the array |

Why does `relax` appear twice? In `plan[0]`, `checks` includes a bounds check on `source[y,x]` and `fast` is `1`. This points to `plan[1]`, an alternative that skips the check if both of its `tests` pass. Each dimension of `source` must be at least as large as the corresponding dimension of `p`. Only one of these two batches runs per call.

If a batch reads a matrix across its rows, `turned` describes the [copy](performance.md#matrices-that-are-read-across-their-rows) that it can read instead: the array, `base`, `step`, `rows`, `columns`, the conditions tested before the dispatch, and in `variant` the number of the batch that reads the copy. `kept` lists the arrays that the batch also reads across their rows but always reads from the original, with the reason. The report shows what is possible. Whether a program makes copies is decided at run time.

To see how VG might divide the work on the CPU, inspect the same loop with `--target native`.

```powershell
$report = .\vg check examples/compute/pressure.vg --target native --plan | ConvertFrom-Json
$report.entries[0].plan[0].schedule
```

The `interior` strategy handles the edges separately. With `swapped` false, the second source axis varies fastest. Other native strategies compute one output at a time (`pointwise`) or up to four adjacent outputs together, preserving each sum's order (`reduction4`). The `guards` list shows the arithmetic tests for the candidate. The dispatch must also be nonempty and any in-place output must pass the alias checks. If a condition fails, VG uses the original loop.

On Vulkan, `shader` means VG swapped the axes in that shader variant. Follow `fast` if present. On either target, `original` comes with a `reason` for keeping the original loop. A null `schedule` means this batch has no separate scheduling decision.

For computations that may run again, a batch’s `reuse` field lists inputs, outputs and the effect of each writer. `conditional region` allows a partial update. `conditional full` runs the whole range if a write occurs. `via` names the upstream writer that supplies the condition. When the compiler rules out reuse, `reuse_rejected` gives the reason. See `loops[].site` in the same batch for source locations.

Use `--dump-plan` with `build` or `run` for a text summary. Set `VG_TRACE=1` when running to see the dimensions and thread count of each actual native row dispatch. For dispatch counts, transfers and timings, see [Measuring](performance.md#measuring).

## Targets

| Target | How `gpu` functions are executed | Needs |
|---|---|---|
| `vulkan` | Compute and draw on the GPU | A GPU driver that supports Vulkan 1.3 |
| `native` | Run on the CPU, without support for graphics. `gpu` functions cannot use vectors and matrices | Nothing |

A program that contains no dispatches, images, meshes or draws is built as `native` and does not use the GPU at run time.

## Program options

Write these options after `--`, or pass them directly to the compiled program:

| Option | Effect |
|---|---|
| `--device NAME` | Selects a Vulkan device whose name contains this text, for example `RTX` or `llvmpipe` |
| `--headless` | Does not open a window. The last frame is written to `preview.png` in the current directory |
| `--frames N` | Ends after `N` frames. Without a window, the default is 1 frame |
| `--size WxH` | Initial size of the window. The default is 960×720 |
| `--storage POLICY` | Where arrays are stored, see [Performance and storage](performance.md#where-arrays-are-stored) |

If the program calls `argumentCount()` or `argument()`, it handles `--frames`, `--size` and the remaining arguments itself.

```powershell
.\vg run examples/graphics/room/main.vg
.\vg run examples/graphics/room/main.vg -- --headless --frames 30 --device RTX
.\vg build examples/simulation/thermal/main.vg --out dist/thermal
.\dist\thermal\main.exe assets/coffee.png --frames 42
```

<a id="output"></a>
## Output folder

`build` puts the program library in `resources/` next to the executable. Its name is `app.dll` on Windows, `app.so` on Linux and `app.dylib` on macOS. `module` puts it next to `vg_module.hpp`. A full `emit` also writes `app.ll`. `emit --abi` and `emit --after` need neither LLVM nor a linker.

Each output folder belongs to only one program or module. The file `vg-files.txt` in it lists the files that the build wrote. A new build replaces only these files. Other files do not change.

- Programs are distinguished by the source file name without its extension. Two programs that are both called `main.vg` replace each other. Use `--out` to separate them.
- If the folder belongs to a program with another name, or has contents but no list, the build reports an error and does not change any file. Choose another folder with `--out`, or empty this one.
- If a build fails, the original files are restored. If a build was forcibly terminated, build once more.
- To distribute a program, copy the whole folder. The executable file reads its code from `resources/` next to it. VG does not have to be installed on the target machine. The operating system and CPU architecture must match the build, and a program that uses the GPU also needs a GPU driver and, on Linux, the Vulkan loader. The PNG and zlib dynamic libraries that Windows needs are already in the folder. On Linux, the downloaded version of VG has libpng inside its programs, and a version compiled from source uses the libpng of the system.

For the macOS developer preview, see the [signing and distribution limits](install.md#macos).

## Environment variables

| Variable | Effect |
|---|---|
| `CC`, `CXX` | The C and C++ compilers for the `--native` files. They must accept the options of GCC, and the C++ compiler must support C++20 |
| `VG_REUSE` | Read at compile time. `off` disables [reuse across calls](performance.md#reusing-a-result-across-calls). `whole` allows only whole results to be reused. On Vulkan, `auto` (the default) chooses between whole and partial updates. `region` prefers partial updates when proven safe. Rebuild after changing it |
| `VG_LAYOUT=off` | Loops always read the original arrays instead of [copies with rows and columns exchanged](performance.md#matrices-that-are-read-across-their-rows). `VG_LAYOUT=force` makes these copies whenever it is possible, even if the program becomes slower |
| `VG_TRACE=1` | On `vulkan`, prints each dispatch, its arrays and dependencies, and whether a layout copy was made, reused or skipped. On `native`, scheduled loops report rows, columns and thread count, plus the cost per point for a single dispatch (`vg_rows`) or the number of steps for a shared team (`vg_steps`) |
| `VG_THREADS=1` | Runs scheduled `native` loops on the calling thread. Loop transformations and vectorization still apply. Only the exact value `1` has an effect. Otherwise VG chooses up to six threads, including the caller |
| `VG_PROFILE=1` | At the end of the program, also prints GPU times and frame intervals, see [Performance and storage](performance.md#measuring) |

## Exit codes

The exit code is 0 on success and 1 for a VG error. Diagnostics go to standard error unless requested in a JSON report. An error in the compiler itself returns 3. Please report it with the source file.
