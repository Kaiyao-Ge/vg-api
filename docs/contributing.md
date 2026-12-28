# Development and testing

[中文](contributing.zh-CN.md)

## Rebuilding after a change

```powershell
cmake --build build/cmake --target install
```

The test command runs this step first.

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

On a [development Mac](install.md#macos), run the CPU session test first. With MoltenVK available, select the Apple GPU and check both targets. For SDK validation, use the Vulkan loader and set `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` and `VK_LAYER_VALIDATE_SYNC=1`.

```sh
VG_TEST_TARGETS=native python3 -m tests test_modules.SessionTest
VG_TEST_VULKAN=Apple VG_TEST_STORAGE=device VG_TEST_ALL_FRAMES=1 \
  python3 -m tests test_modules.SessionTest test_targets.ThermalComputeTest
```

Opening a GPU takes longer than most test programs run. So each test process starts one compiler and one launcher that stay open and handle its programs one after the other (`tests/serve/`). They call the same functions as `vg` and `launchers/vulkan`. If one of them crashes, the current test fails and the next test starts a new one. The validation layer reports objects that were never destroyed only when the GPU is closed, so such a message appears at the end of the run and does not name the test.

Tests of the command line, of finished programs and of C++ projects start the real programs. The resident Vulkan launcher releases each program library and its `--native` library after the run. The next command can load a new build from the same folder.

The C++ programs that call VG in the tests are in `tests/hosts/`. They are compiled together with VG and link the same runtime as the launchers, so the runtime is compiled only once. Three tests compile the runtime again in a project that adds VG with `add_subdirectory`: `test_targets.ThermalComputeTest`, which builds the [thermal](../examples/simulation/thermal/main.cpp) example, the test with Visual C++, and the test that changes an imported file.

## Reference implementation and differential testing

`tests/reference.py` is an interpreter for the subset with scalars and arrays. It is implemented separately from the compiler. Differential testing uses it to compute the correct results of random programs, and compares them with the results of each target:

```powershell
python -m tests.differential --targets native --seeds 0 1
python -m tests.differential --targets native vulkan --extended
```

If the results differ, the original program and a reduced program are written to `build/differential/`. [Section 11.3 of the specification](spec.zh-CN.md#s11) (in Chinese) lists the tests for each language rule.

## Performance comparison

[tests/bench](../tests/bench/README.md) compares graphics programs with hand-written Vulkan and compute programs with hand-written CUDA. [tests/ports](../tests/ports/README.md) compares the examples that were adapted from the NVIDIA CUDA Samples and micrograd with the originals. Close other programs that use the GPU when you measure.

## Generating the documentation

The documentation consists of the Markdown files in `docs/`. The English pages are named `X.md` and the Chinese pages `X.zh-CN.md`. The language specification exists only in Chinese for now. With [Doxygen](https://www.doxygen.nl/) 1.10 or later you can generate web pages with a search field. This step also needs Python, and VG must be built and installed with the `vulkan` target first, because the compiler provides the contents of the page [How programs are compiled](process.md). Only the examples of this page are compiled. They are not run, so no GPU is needed. Run:

```powershell
cmake -S . -B build/cmake
cmake --build build/cmake --target docs
```

Open `build/docs/index.html`. The Chinese pages are in `build/docs/zh-CN`. The pages work offline and can also be placed on a static website. After a push to `main`, GitHub Actions generates the same pages and publishes them on [GitHub Pages](https://kaiyao-ge.github.io/vg-api/). For this, the source of Pages in the repository settings must first be set to GitHub Actions.

Each `diff` block in `docs/process.md` contains the two versions of one example. When the web pages are generated, [process.py](site/process.py) compiles both versions and replaces the block with the source and a list of steps, and the reader can switch between the versions.

`python -m tests test_docs` checks the links and the completeness of the library reference, compiles and runs the complete programs in the documentation, and compiles the versions in `docs/process.md`. It also checks that both languages show the same programs. The drawing programs and the versions in `docs/process.md` are skipped unless `VG_TEST_VULKAN` is set.

## Code conventions

- C++20, in a style close to C. Names use camelCase, the indentation is two spaces, and a line has at most 120 characters.
- Comments are in English and explain only what the code itself does not show.
- New capabilities go into the standard library, written in VG, where possible. The compiler is changed only if a library cannot express the capability. Such a change generalizes the existing rules and avoids special cases for a single function.
- Before you fix a bug, add a test that reproduces it.

## Continuous integration

GitHub Actions builds and tests VG for pushes to `main` and for pull requests. It uses Ubuntu 24.04. First it tests the compiler and `native` in an environment without Vulkan, then it runs the GPU tests on the CPU with llvmpipe. Tests on Windows and on discrete GPUs have to be run on your own machine.

## Releases

Set an unused version in the `project` line of `CMakeLists.txt` and update `.github/release.md`. After committing both to `main`, run **Release** manually in GitHub Actions. It tests the compiler archives without build tools on Windows Server 2022 and 2025 and on Ubuntu 18.04 through 26.04. The `macos-preview` job builds and runs `native` examples and C++ modules on Apple Silicon without uploading an archive. A manual run leaves the two archives and one cross-platform `vg-language.vsix` in **Artifacts** for inspection. It creates no release.

After checking the artifacts, tag the tested commit. Replace `X.Y.Z` with the version from `CMakeLists.txt`.

```powershell
git tag vX.Y.Z
git push origin vX.Y.Z
```

Pushing the tag rebuilds all three files and attaches them to a draft prerelease. GitHub's Windows runners have no GPU. On a Windows computer with a GPU, unpack the draft's Windows archive and run the three commands in [Checking the installation](install.md#checking-the-installation). [Install the VSIX](editor.md) from the draft and check navigation with that compiler. Then publish the draft on [Releases](https://github.com/Kaiyao-Ge/vg-api/releases).
