# 开发与测试

[English](contributing.md)

## 修改之后重新构建

```powershell
cmake --build build/cmake --target install
```

测试命令会先自动执行这一步。

## 运行测试

测试使用 Python 3.12 或更新版本的标准库，不需要安装其他包。测试着色器需要 Vulkan SDK 中的 `spirv-val`。

```powershell
python -m tests
python -m tests test_shapes test_filter
python -m tests test_shapes.ShapesTest -j 4
```

第一条运行全部测试，后两条只运行指定的模块或类。`-j` 指定进程数。测试在离屏方式下运行。真实窗口的测试只在设置 `VG_TEST_WINDOW=1` 时运行，它会占用鼠标和键盘。

| 环境变量 | 作用 |
|---|---|
| `VG_TEST_VULKAN` | 运行 GPU 测试的设备，写名称的一部分，例如 `RTX`、`llvmpipe`。Windows 上默认是 `RTX`；Linux 和 macOS 上不设置时，许多测试会跳过 Vulkan |
| `VG_TEST_TARGETS` | 只测试列出的目标，例如 `native` |
| `VG_TEST_STORAGE` | 用 `mapped` 测 CPU 直接访问，用 `device` 测通过中转缓冲区传输 |
| `VG_TEST_ALL_FRAMES` | 设为 `1` 时检查长动画的每一帧 |

在 Windows 上，GPU 测试默认打开 Vulkan 验证层和同步检查，任何报告都算失败。

在 [Mac 开发环境](install.zh-CN.md#macos)中先测 CPU 会话。装好 MoltenVK 后，选定 Apple GPU，测试两个目标。使用 SDK 验证层时，通过 Vulkan 加载库运行，并设置 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` 和 `VK_LAYER_VALIDATE_SYNC=1`。

```sh
VG_TEST_TARGETS=native python3 -m tests test_modules.SessionTest
VG_TEST_VULKAN=Apple VG_TEST_STORAGE=device VG_TEST_ALL_FRAMES=1 \
  python3 -m tests test_modules.SessionTest test_targets.ThermalComputeTest
```

打开 GPU 的时间比大多数测试程序的运行时间还长。所以每个测试进程启动一个编译器和一个启动器，它们保持运行，依次处理这个进程的程序（`tests/serve/`），调用的函数与 `vg` 和 `launchers/vulkan` 相同。其中一个崩溃时，当前测试失败，下一个测试会重新启动它。验证层在关闭 GPU 时才报告没有销毁的对象，所以这种消息出现在全部测试的最后，不指明是哪个测试。

检查命令行、成品程序和 C++ 工程的测试仍然启动真正的程序。常驻 Vulkan 启动器在每次运行结束后释放程序库和 `--native` 用户库。下一条命令可以在同一目录装载新构建。

测试中调用 VG 的 C++ 程序放在 `tests/hosts/`。它们和 VG 一起编译，连接启动器使用的同一份运行时，所以运行时只编译一次。有三个测试会在用 `add_subdirectory` 加入 VG 的工程里重新编译运行时：编译 [thermal](../examples/simulation/thermal/main.cpp) 例子的 `test_targets.ThermalComputeTest`、使用 Visual C++ 的测试，以及修改导入文件的测试。

## 参考实现和差分测试

`tests/reference.py` 是标量和数组子集的解释器，与编译器分开实现。差分测试用它生成随机程序的正确结果，再与各目标比较：

```powershell
python -m tests.differential --targets native --seeds 0 1
python -m tests.differential --targets native vulkan --extended
```

不一致时，原程序和缩减后的程序写入 `build/differential/`。各条语言规则对应的测试见[规范第 11.3 节](spec.zh-CN.md#s11)。

## 性能对照

[tests/bench](../tests/bench/README.zh-CN.md) 比较图形程序与手写 Vulkan、计算程序与手写 CUDA。[tests/ports](../tests/ports/README.zh-CN.md) 把改写自 NVIDIA CUDA Samples 和 micrograd 的示例与原版比较。测量时关闭其他占用显卡的程序。

## 生成文档

文档是 `docs/` 中的 Markdown 文件。英文页面的文件名是 `X.md`，中文页面是 `X.zh-CN.md`。语言规范目前只有中文版。安装 [Doxygen](https://www.doxygen.nl/) 1.10 或更新版本后，可以生成带搜索的网页。这一步还需要 Python，并且要先编译并安装带有 `vulkan` 目标的 VG，因为[编译过程](process.zh-CN.md)一页的内容由编译器给出。生成时只编译这一页的示例，不运行它们，因此不需要显卡：

```powershell
cmake -S . -B build/cmake
cmake --build build/cmake --target docs
```

英文页面的入口是 `build/docs/index.html`，中文页面在 `build/docs/zh-CN` 中。页面可以离线使用，也可以放到静态网站上。推送到 `main` 之后，GitHub Actions 生成同样的网页并发布到 [GitHub Pages](https://kaiyao-ge.github.io/vg-api/)。仓库设置中 Pages 的来源要先选为 GitHub Actions。

`docs/process.md` 中的每个 `diff` 块对应一个例子的两个版本。生成网页时，[process.py](site/process.py) 编译这两个版本，用可以切换的源码和步骤列表代替这个块。

`python -m tests test_docs` 检查链接、库参考是否完整，编译和运行文档中的完整程序，并编译 `docs/process.md` 中的各个版本，还检查两种语言的页面列出的程序是否相同。绘制的程序和 `docs/process.md` 需要设置 `VG_TEST_VULKAN`，否则跳过。

## 代码约定

- C++20，写法接近 C。名称用 camelCase，缩进两格，每行不超过 120 个字符。
- 注释用英文，只说明代码本身看不出来的内容。
- 新能力优先用 VG 写进标准库。只有库无法表达时才修改编译器，修改时推广已有的规则，避免为单个函数增加特例。
- 修复错误时先加入能重现它的测试。

## 持续集成

GitHub Actions 对 `main` 的推送和合并请求构建并测试 VG。它使用 Ubuntu 24.04，先在没有 Vulkan 的环境中测试编译器和 `native`，再用 llvmpipe 在 CPU 上运行 GPU 测试。Windows 和独立显卡上的测试需要在本机运行。

## 发布

在 `CMakeLists.txt` 的 `project` 一行填写未用过的版本号，并更新 `.github/release.md` 中的发布说明。两者提交到 `main` 之后，在 GitHub Actions 中手动运行 **Release** 工作流。它会在没有构建工具的 Windows Server 2022、2025 和 Ubuntu 18.04 到 26.04 上试运行编译器。`macos-preview` 在 Apple 芯片 Mac 上构建并运行 `native` 示例和 C++ 模块，不上传 Mac 压缩包。手动运行只在 **Artifacts** 中保留两个编译器压缩包和一个跨平台的 `vg-language.vsix` 供检查，不创建 Release。

检查通过后，给测试过的提交打标签。把 `X.Y.Z` 换成 `CMakeLists.txt` 中的版本号。

```powershell
git tag vX.Y.Z
git push origin vX.Y.Z
```

推送标签后，工作流会重新生成这三个文件，附在预发布版本的草稿中。GitHub 的 Windows 机器没有显卡。请在有显卡的 Windows 电脑上解压草稿中的 Windows 压缩包，执行[检查安装](install.zh-CN.md#检查安装)中的三条命令，再[安装草稿中的 VSIX](editor.zh-CN.md)，用该编译器检查跳转功能。最后在 [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) 页面发布草稿。
