# Command line

[中文](cli.zh-CN.md)

`vg` compiles and runs `.vg` files. Write `.\vg` in PowerShell on Windows, and `./vg` on Linux and in WSL. Without arguments, it shows help.

| Command | Effect |
|---|---|
| `vg run SOURCE [OPTION]... [-- ARGUMENT...]` | Compiles and runs. The arguments after `--` are passed to the program |
| `vg build SOURCE [OPTION]...` | Compiles to a standalone program and prints the path of the executable file |
| `vg module SOURCE --export FUNCTION... --out FOLDER` | Generates a module that a C++ program can call, see [Calling C and C++, and being called](interop.md) |
| `vg emit SOURCE --out FOLDER [OPTION]...` | Writes everything that the compiler produces, for inspection and testing |
| `vg --version` | Prints the version |

## Compiler options

| Option | Applies to | Effect |
|---|---|---|
| `--target vulkan\|native` | All | Where `gpu` functions run. The default is `vulkan` |
| `--out FOLDER` | All | Output location. By default, `run` and `build` use `dist/<target>/<source file name without extension>/` in the VG directory |
| `--native FILE` | `run`, `build` | Adds a C or C++ source file that implements `extern cpu` functions. Can be repeated |
| `--dump-plan` | `run`, `build` | Lists the source location, the reads and writes, and the storage decisions of each dispatch |
| `--export FUNCTION...` | `module`, `emit` | Functions that can be called from C++ |
| `--after PLACE` | `emit` | Stops at `typed`, `access`, `streams`, `logical`, `target` or `plan` and writes the text |
| `--no-fuse` | `emit` | Does not fuse loops or merge draws |
| `--reference` | `emit` | Computes integer sums and scans with the sequential definitions in the library, and also keeps the bounds checks of accesses that can be proved safe |

## Targets

| Target | How `gpu` functions are executed | Needs |
|---|---|---|
| `vulkan` | Compute and draw on the GPU | A GPU driver that supports Vulkan 1.3 |
| `native` | Run sequentially on the CPU, without support for graphics. `gpu` functions cannot use vectors and matrices | Nothing |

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

Each output folder belongs to only one program or module. The file `vg-files.txt` in it lists the files that the build wrote. A new build replaces only these files. Other files do not change.

- Programs are distinguished by the source file name without its extension. Two programs that are both called `main.vg` replace each other. Use `--out` to separate them.
- If the folder belongs to a program with another name, or has contents but no list, the build reports an error and does not change any file. Choose another folder with `--out`, or empty this one.
- If a build fails, the original files are restored. If a build was forcibly terminated, build once more.
- To distribute a program, copy the whole folder. The executable file reads its code from `resources/` next to it. VG does not have to be installed on the target machine. The operating system must be the same, and a program that uses the GPU also needs a GPU driver and, on Linux, the Vulkan loader. The PNG and zlib dynamic libraries that Windows needs are already in the folder. On Linux, the downloaded version of VG has libpng inside its programs, and a version compiled from source uses the libpng of the system.

## Environment variables

| Variable | Effect |
|---|---|
| `CC`, `CXX` | The C and C++ compilers for the `--native` files. They must accept the options of GCC, and the C++ compiler must support C++20 |
| `VG_PROFILE=1` | At the end of the program, also prints GPU times and frame intervals, see [Performance and storage](performance.md#measuring) |

## Exit codes

The exit code is 0 if the program ends normally. It is 1 for a VG error, and the reason is written to standard error. It is 3 for an error in the compiler itself. Please report it with the source file.
