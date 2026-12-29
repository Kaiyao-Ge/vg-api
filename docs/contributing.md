# Development and testing

[中文](contributing.zh-CN.md)

## Rebuilding after a change

```powershell
cmake --build build/cmake --target install
```

`python -m tests` builds `install`, the resident compiler and launcher tools (`serve`) and the C++ test hosts (`tests/hosts/all`). First prepare LLVM and the linker as described in [Installation](install.md#compiling-from-source).

## Running the tests

The tests use only the standard library of Python 3.12 or later and need no other packages. The shader tests need `spirv-val` from the Vulkan SDK.

```powershell
python -m tests
python -m tests test_shapes test_filter
python -m tests test_shapes.ShapesTest -j 4
```

The first command runs all tests. The other two run only the given modules or classes. `-j` sets the number of processes. The tests run without windows. Tests with real windows run only if `VG_TEST_WINDOW=1` is set, and they take over the mouse and the keyboard.

| Environment variable | Effect |
|---|---|
| `VG_TEST_VULKAN` | The device for the GPU tests, given as a part of its name, for example `RTX` or `llvmpipe`. The default is `RTX` on Windows. On Linux and macOS, many tests skip Vulkan if it is unset |
| `VG_TEST_TARGETS` | Test only the listed targets, for example `native` |
| `VG_TEST_STORAGE` | Use `mapped` for direct CPU access or `device` to test transfers through staging buffers |
| `VG_TEST_ALL_FRAMES` | Set to `1` to check every frame of long animations |

On Windows, the GPU tests turn on the Vulkan validation layers and synchronization validation by default. Any message counts as a failure.

On a Mac, follow the [development build instructions](install.md#macos-development). The tests use `build/cmake` and `build/vg`. The preview script installs a separate copy in `build/macos/vg`. Run these commands in the repository root, with the Vulkan loader and MoltenVK configured for the GPU checks.

```sh
VG_TEST_TARGETS=native python3 -m tests test_modules.SessionTest
VG_TEST_VULKAN=Apple VG_TEST_STORAGE=device VG_TEST_ALL_FRAMES=1 \
  python3 -m tests test_modules.SessionTest test_targets.ThermalComputeTest test_gpt
./vg run examples/graphics/tide/main.vg -- --device Apple --headless --shot 0 --preview build/tide.png
```

The GPT tests check training and recovery from a checkpoint. Inspect `build/tide.png` for a rendered frame. To enable validation, set `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` and `VK_LAYER_VALIDATE_SYNC=1`.

Opening a GPU takes longer than most test programs run. So each test process starts one compiler and one launcher that stay open and handle its programs one after the other (`tests/serve/`). They call the same functions as `vg` and `launchers/vulkan`. If one of them crashes, the current test fails and the next test starts a new one. The validation layer reports objects that were never destroyed only when the GPU is closed, so such a message appears at the end of the run and does not name the test.

Tests of the command line, of finished programs and of C++ projects start the real programs. The resident Vulkan launcher releases each program library and its `--native` library after the run. The next command can load a new build from the same folder.

The C++ programs that call VG in the tests are in `tests/hosts/`. They are compiled together with VG and link the same runtime as the launchers, so the runtime is compiled only once. Three tests compile the runtime again in a project that adds VG with `add_subdirectory`: `test_targets.ThermalComputeTest`, which builds the [thermal](https://github.com/Kaiyao-Ge/vg-api/blob/main/examples/simulation/thermal/main.cpp) example, the test with Visual C++, and the test that changes an imported file.

## Reference implementation and differential testing

`tests/reference.py` is an interpreter for the subset with scalars and arrays. It is implemented separately from the compiler. Differential testing uses it to compute the correct results of random programs, and compares them with the results of each target:

```powershell
python -m tests.differential --targets native --seeds 0 1
python -m tests.differential --targets native vulkan --extended
```

If the results differ, the original program and a reduced program are written to `build/differential/`. [Section 11.3 of the specification](spec.zh-CN.md#s11) (in Chinese) lists the tests for each language rule.

## Performance comparison

[tests/bench](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.md) compares graphics programs with hand-written Vulkan and compute programs with hand-written CUDA. [tests/ports](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/README.md) compares the examples that were adapted from the NVIDIA CUDA Samples and micrograd with the originals. The [GPT-2 comparison](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.md) uses PyTorch and llm.c and lists its additional dependencies separately. Close other programs that use the GPU when you measure.

## Generating the documentation

[Doxyfile](https://github.com/Kaiyao-Ge/vg-api/blob/main/docs/site/Doxyfile) lists the pages from `docs/`, `examples/` and `tests/` in sidebar order. List the English path `X.md` once in `INPUT`. The builder also looks for `X.zh-CN.md` and includes each language that exists. The specification currently has only a Chinese edition. Source listings come from `lib/` and `examples/`.

For a nested page, add its English path under the parent in `SUBPAGES` in [build.py](https://github.com/Kaiyao-Ge/vg-api/blob/main/docs/site/build.py). Link to it in both versions of the parent with plain link text and no fragment. The builder uses the first such link to create a Doxygen subpage. In packaged documentation, link to pages under `tests/` with the repository’s GitHub `blob/main/` URL because the package omits `tests/`.

[Build and install the compiler](install.md#compiling-from-source), then configure CMake with Python and [Doxygen](https://www.doxygen.nl/) 1.10 or later on your path. A native-only build is sufficient to generate the site.

```powershell
cmake -S . -B build/cmake
cmake --build build/cmake --target docs
```

Open `build/docs/index.html` or `build/docs/zh-CN/index.html` offline. [The Documentation workflow](https://github.com/Kaiyao-Ge/vg-api/blob/main/.github/workflows/pages.yml) runs on pushes to `main` and on manual dispatch. It builds VG, runs `docs/site/build.py` with Doxygen 1.10 and uploads `build/docs` to [GitHub Pages](https://kaiyao-ge.github.io/vg-api/). Set the repository’s Pages source to GitHub Actions to enable deployment.

For [How programs are compiled](process.md), [process.py](https://github.com/Kaiyao-Ge/vg-api/blob/main/docs/site/process.py) obtains JSON from `vg check FILE --target vulkan --plan`. Four `diff` blocks compare source edits. Each original hunk must match exactly once in the linked program. The Tidal Ruins example instead compares the same source with `VG_REUSE=auto` and `VG_REUSE=off`. These static plans require neither a Vulkan launcher nor a GPU.

`python -m tests test_docs` checks page coverage, relative links, library headings and consistency across languages. It checks the interactive plans even without a Vulkan device. It also runs self-contained VG programs from the Markdown pages. Examples that call `present` require `VG_TEST_VULKAN` and run headless for two frames.

## Code conventions

- C++20, in a style close to C. Names use camelCase, the indentation is two spaces, and a line has at most 120 characters.
- Comments are in English and explain only what the code itself does not show.
- New capabilities go into the standard library, written in VG, where possible. The compiler is changed only if a library cannot express the capability. Such a change generalizes the existing rules and avoids special cases for a single function.
- Before you fix a bug, add a test that reproduces it.

## Continuous integration

GitHub Actions builds and tests VG for pushes to `main` and for pull requests. It uses Ubuntu 24.04. First it tests the compiler and `native` in an environment without Vulkan, then it runs the GPU tests on the CPU with llvmpipe. Tests on Windows and on discrete GPUs have to be run on your own machine.

## Releases

Set the same unused version in `CMakeLists.txt` (`project`) and `editors/vscode/{package.json,package-lock.json}`. Update `.github/release.md`. After committing the changes to `main`, run **Release** manually in GitHub Actions. It tests both archives without build tools on Windows Server 2022 and 2025 and on Ubuntu 18.04 through 26.04. A manual run leaves two compiler archives and `vg-language.vsix` in **Artifacts** for inspection. It creates no release.

After checking the artifacts, tag the tested commit. Replace `X.Y.Z` with the version from `CMakeLists.txt`.

```powershell
git tag vX.Y.Z
git push origin vX.Y.Z
```

[Release](https://github.com/Kaiyao-Ge/vg-api/blob/main/.github/workflows/release.yml) rebuilds the packages on a `v*` tag push. The draft job waits for `try-linux`, `try-windows` and `vscode`, then checks that the tag matches `project(vg VERSION …)` and creates a draft prerelease with all three files.

The same tag starts [macOS preview](https://github.com/Kaiyao-Ge/vg-api/blob/main/.github/workflows/macos.yml) independently. It builds the local preview, checks for MoltenVK, runs native examples and C++ hosts, trains GPT-2 for one step and reads back the checkpoint. It compiles Tidal Ruins without running it. The workflow needs no GPU and uploads no package.

To retry, run **macOS preview** from `main`. Leave `version` blank to check the selected revision or enter a published version without the `v`, such as `0.3.0`. For that release the workflow supplies the missing `cmake/macos.sh` from its own revision. Earlier releases lack GPT-2 and Tidal Ruins.

On a Windows computer with a GPU, unpack the draft’s Windows archive and run the three commands in [Checking the installation](install.md#checking-the-installation). [Install the VSIX](editor.md) from the draft and check navigation with that compiler. Then publish the draft on [Releases](https://github.com/Kaiyao-Ge/vg-api/releases).
