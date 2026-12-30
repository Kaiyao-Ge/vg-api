# 开发与测试

[English](contributing.md)

## 修改之后重新构建

```powershell
cmake --build build/cmake --target install
```

`python -m tests` 会构建 `install`、常驻编译器和启动器工具（`serve`），以及 C++ 测试宿主（`tests/hosts/all`）。首次使用时先按[安装说明](install.zh-CN.md#从源码编译)准备 LLVM 和链接器。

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

在 Mac 上先按[开发构建说明](install.zh-CN.md#macos-development)编译。测试使用 `build/cmake` 和 `build/vg`，预览版脚本另行安装到 `build/macos/vg`。在仓库根目录执行以下命令，测试 GPU 前先配置 Vulkan 加载库和 MoltenVK。

```sh
VG_TEST_TARGETS=native python3 -m tests test_modules.SessionTest
VG_TEST_VULKAN=Apple VG_TEST_STORAGE=device VG_TEST_ALL_FRAMES=1 \
  python3 -m tests test_modules.SessionTest test_targets.ThermalComputeTest test_gpt
./vg run examples/graphics/tide/main.vg -- --device Apple --headless --shot 0 --preview build/tide.png
```

GPT 测试会检查训练和从检查点恢复的结果。打开 `build/tide.png` 查看离屏绘制的一帧。要启用验证层，请设置 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` 和 `VK_LAYER_VALIDATE_SYNC=1`。

打开 GPU 的时间比大多数测试程序的运行时间还长。所以每个测试进程启动一个编译器和一个启动器，它们保持运行，依次处理这个进程的程序（`tests/serve/`），调用的函数与 `vg` 和 `launchers/vulkan` 相同。其中一个崩溃时，当前测试失败，下一个测试会重新启动它。验证层在关闭 GPU 时才报告没有销毁的对象，所以这种消息出现在全部测试的最后，不指明是哪个测试。

检查命令行、成品程序和 C++ 工程的测试仍然启动真正的程序。常驻 Vulkan 启动器在每次运行结束后释放程序库和 `--native` 用户库。下一条命令可以在同一目录装载新构建。

测试中调用 VG 的 C++ 程序放在 `tests/hosts/`。它们和 VG 一起编译，连接启动器使用的同一份运行时，所以运行时只编译一次。有三个测试会在用 `add_subdirectory` 加入 VG 的工程里重新编译运行时：编译 [thermal](https://github.com/Kaiyao-Ge/vg-api/blob/main/examples/simulation/thermal/main.cpp) 例子的 `test_targets.ThermalComputeTest`、使用 Visual C++ 的测试，以及修改导入文件的测试。

## 参考实现和差分测试

`tests/reference.py` 是标量和数组子集的解释器，与编译器分开实现。差分测试用它生成随机程序的正确结果，再与各目标比较：

```powershell
python -m tests.differential --targets native --seeds 0 1
python -m tests.differential --targets native vulkan --extended
```

不一致时，原程序和缩减后的程序写入 `build/differential/`。各条语言规则对应的测试见[规范第 11.3 节](spec.zh-CN.md#s11)。

## 性能对照

[tests/bench](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/bench/README.zh-CN.md) 比较图形程序与手写 Vulkan、计算程序与手写 CUDA。[tests/ports](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/README.zh-CN.md) 把改写自 NVIDIA CUDA Samples 和 micrograd 的示例与原版比较。[GPT-2 对照](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/ports/gpt/README.zh-CN.md)使用 PyTorch 和 llm.c，所需的额外依赖见该页面。测量时关闭其他占用显卡的程序。

## 生成文档

在 [build.py](https://github.com/Kaiyao-Ge/vg-api/blob/main/docs/site/build.py) 的 `SECTIONS` 中为新页面登记一次英文路径，省略扩展名。把译文放在同目录的 `X.zh-CN.md`，两种语言相互链接，共用示例代码。章节标题和正文可以翻译。引用 `tests/` 中的资料时使用仓库的 GitHub `blob/main/` 地址，安装包不包含该目录。

先[编译并安装 VG](install.zh-CN.md#从源码编译)。生成网站需要 Python 3.12 或更新版本、Node.js 24 和 npm。构建脚本首次运行或锁文件变化时在 `build/site` 里安装依赖。只构建了 native 启动器也可以生成网站。

```powershell
python docs/site/build.py
python docs/site/build.py --dev
python -m http.server 8000 --bind 127.0.0.1 --directory build/docs
```

打开 `http://127.0.0.1:8000/vg-api/`。本地预览用当前工作区生成两个版本，分别测试根路径和 `/dev/` 下的页面、搜索和链接。可直接在 GitHub 或安装包中阅读原始 Markdown。

[编译过程](process.zh-CN.md)里的计划由 [process.py](https://github.com/Kaiyao-Ge/vg-api/blob/main/docs/site/process.py) 调用 `vg check FILE --target vulkan --plan` 生成。四个 `diff` 代码块中的原文必须在示例中恰好出现一次。潮汐遗迹的源码不变，对照 `VG_REUSE=auto` 和 `VG_REUSE=off`。

运行 `python -m unittest tests.test_docs` 核对语言版本、命令行选项、错误编号、库声明、链接、执行计划和示例。设置 `VG_TEST_VULKAN` 后还会离屏运行图形示例。若修改了教程画面，请在有 Vulkan 设备的机器上运行 `python docs/site/tutorial.py`，查看新图片并随教程一起提交。

[Documentation 工作流](https://github.com/Kaiyao-Ge/vg-api/blob/main/.github/workflows/pages.yml)在合并前用浏览器测试网站。只有 `main` 可以部署。开发版使用当前源码。发行版使用 `main` 上最近一次修改 `docs/site/release.txt` 的提交，包括当时的文档、示例和编译器。更新发行版手册时，在完整文档准备好后把该文件首行改为已发布的标签，同时更新[版本记录](releases.zh-CN.md)。修订同一版手册时，改动第二行的修订说明。工作流会核对该提交的编译器、运行时和标准库是否与标签一致。

## 代码约定

- C++20，写法接近 C。名称用 camelCase，缩进两格，每行不超过 120 个字符。
- 注释用英文，只说明代码本身看不出来的内容。
- 新能力优先用 VG 写进标准库。只有库无法表达时才修改编译器，修改时推广已有的规则，避免为单个函数增加特例。
- 修复错误时先加入能重现它的测试。

## 持续集成

GitHub Actions 对 `main` 的推送和合并请求构建并测试 VG。它使用 Ubuntu 24.04，先在没有 Vulkan 的环境中测试编译器和 `native`，再用 llvmpipe 在 CPU 上运行 GPU 测试。Windows 和独立显卡上的测试需要在本机运行。

## 发布

在 `CMakeLists.txt` 的 `project` 一行和 `editors/vscode/{package.json,package-lock.json}` 中填写相同且未用过的版本号。更新 `.github/release.md` 中的发布说明。将改动提交到 `main` 后，在 GitHub Actions 中手动运行 **Release**。它会在没有构建工具的 Windows Server 2022、2025 和 Ubuntu 18.04 到 26.04 上试运行相应的编译器压缩包。手动运行只在 **Artifacts** 中保留两个压缩包和 `vg-language.vsix` 供检查，不创建 Release。

检查通过后，给测试过的提交打标签。把 `X.Y.Z` 换成 `CMakeLists.txt` 中的版本号。

```powershell
git tag vX.Y.Z
git push origin vX.Y.Z
```

推送 `v*` 标签后，[Release 工作流](https://github.com/Kaiyao-Ge/vg-api/blob/main/.github/workflows/release.yml)会重新打包。草稿任务等待 `try-linux`、`try-windows` 和 `vscode` 通过，再核对标签与 `project(vg VERSION …)` 中的版本号，把三个文件附在预发布草稿中。

同一标签还会独立触发 [macOS preview](https://github.com/Kaiyao-Ge/vg-api/blob/main/.github/workflows/macos.yml)。它构建本机预览版，检查包内是否有 MoltenVK，运行 `native` 示例和 C++ 宿主，训练一步 GPT-2 并读回检查点。潮汐遗迹只编译，不运行。全程无需 GPU，不上传安装包。

要重试，请在 `main` 分支手动运行 **macOS preview**。`version` 留空时检查所选提交，也可填写已发布的版本号，如 `0.3.0`，省略前缀 `v`。检查这个版本时，工作流会从自身所在的提交补入 `cmake/macos.sh`。更早的版本缺少 GPT-2 和潮汐遗迹。

请在有显卡的 Windows 电脑上解压草稿中的 Windows 压缩包，执行[检查安装](install.zh-CN.md#检查安装)中的三条命令，再[安装草稿中的 VSIX](editor.zh-CN.md)，用该编译器检查跳转功能。最后在 [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) 页面发布草稿。
