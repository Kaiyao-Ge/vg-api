# 命令行

[English](cli.md)

`vg` 编译并运行 `.vg` 文件。Windows 的 PowerShell 中写 `.\vg`，Linux 和 WSL 中写 `./vg`。不带参数运行会显示帮助。

| 命令 | 作用 |
|---|---|
| `vg run 源文件 [选项] [-- 参数]` | 编译并运行。`--` 之后的参数交给程序 |
| `vg build 源文件 [选项]` | 编译成独立程序，打印可执行文件的路径 |
| `vg module 源文件 --export 函数... --out 文件夹` | 生成 C++ 程序可以调用的模块，见[与 C 和 C++ 互相调用](interop.zh-CN.md) |
| `vg emit 源文件 --out 文件夹 [选项]` | 写出编译器的全部产物，供查看和测试 |
| `vg --version` | 打印版本号 |

## 编译选项

| 选项 | 适用于 | 作用 |
|---|---|---|
| `--target vulkan\|native` | 全部 | `gpu` 函数在哪里运行。默认 `vulkan` |
| `--out 文件夹` | 全部 | 输出位置。`run` 和 `build` 默认使用 VG 目录下的 `dist/<目标>/<源文件主名>/` |
| `--native 文件` | `run`、`build` | 加入实现 `extern cpu` 函数的 C 或 C++ 源文件，可以重复 |
| `--dump-plan` | `run`、`build` | 列出每次派发的位置、读写和存储决定 |
| `--export 函数...` | `module`、`emit` | 可从 C++ 调用的函数 |
| `--after 位置` | `emit` | 在 `typed`、`access`、`streams`、`logical`、`target` 或 `plan` 处停下，写出文本 |
| `--no-fuse` | `emit` | 不合并循环和绘制 |
| `--reference` | `emit` | 用库中的顺序定义计算整数求和与扫描，也保留能够证明安全的下标检查 |

## 目标

| 目标 | `gpu` 函数的执行方式 | 需要 |
|---|---|---|
| `vulkan` | 在显卡上计算和绘制 | 支持 Vulkan 1.3 的显卡驱动 |
| `native` | 在 CPU 上依次执行，不支持图形。`gpu` 函数不能使用向量和矩阵 | 无 |

不含派发、图像、网格和绘制的程序按 `native` 构建，运行时不启动显卡。

## 程序的选项

这些选项写在 `--` 之后，或直接交给编译好的程序：

| 选项 | 作用 |
|---|---|
| `--device 名称` | 选择名称中含有这段文字的 Vulkan 设备，例如 `RTX`、`llvmpipe` |
| `--headless` | 不打开窗口。最后一帧写入当前目录的 `preview.png` |
| `--frames N` | 运行 `N` 帧后结束。离屏时默认 1 帧 |
| `--size 宽x高` | 窗口的初始尺寸，默认 960×720 |
| `--storage 策略` | 数组的存储位置，见[性能与存储](performance.zh-CN.md#数组的存储位置) |

程序调用 `argumentCount()` 或 `argument()` 时，`--frames`、`--size` 和其余参数由它自己处理。

```powershell
.\vg run examples/graphics/room/main.vg
.\vg run examples/graphics/room/main.vg -- --headless --frames 30 --device RTX
.\vg build examples/simulation/thermal/main.vg --out dist/thermal
.\dist\thermal\main.exe assets/coffee.png --frames 42
```

<a id="output"></a>
## 输出文件夹

每个输出文件夹只属于一个程序或模块。其中的 `vg-files.txt` 列出构建写入的文件。再次构建时只替换这些文件，其他文件保持不变。

- 程序用源文件主名区分。两个都叫 `main.vg` 的程序会互相替换，请用 `--out` 分开。
- 文件夹属于另一个名称的程序，或者有内容却没有清单时，构建报错并且不改动任何文件。用 `--out` 另选文件夹，或者清空它。
- 构建失败时恢复原来的文件。构建被强行终止时，再构建一次即可。
- 分发程序时复制整个文件夹。可执行文件从旁边的 `resources/` 读取代码。目标机器不用安装 VG，操作系统须相同，使用显卡的程序还需要显卡驱动，Linux 上还需要 Vulkan 加载库。Windows 所需的 PNG 和 zlib 动态库已经收集在文件夹中。Linux 上，下载的 VG 已经把 libpng 装进程序，从源码编译的 VG 使用系统的 libpng。

## 环境变量

| 变量 | 作用 |
|---|---|
| `CC`、`CXX` | 编译 `--native` 文件的 C 和 C++ 编译器。需要接受 GCC 的选项，C++ 编译器还要支持 C++20 |
| `VG_PROFILE=1` | 程序结束时多输出 GPU 时间和帧间隔，见[性能与存储](performance.zh-CN.md#测量) |

## 退出码

程序正常结束时为 0。VG 错误为 1，原因写到标准错误。编译器自身的错误为 3，请附上源文件报告。
