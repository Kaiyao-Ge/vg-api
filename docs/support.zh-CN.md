# 平台支持与限制

[English](support.md)

VG 仍在实验阶段，语法和行为可能改变。升级前请查看[版本记录](releases.zh-CN.md)。

## 系统

| 系统 | 获取方式 | 图形环境 |
|---|---|---|
| Windows 10 或更新版本，x86-64 | [下载 Windows 包](install.zh-CN.md#下载) | 支持 Vulkan 1.3 的驱动 |
| Linux（含 WSL），x86-64，glibc 2.27 或更新版本 | [下载 Linux 包](install.zh-CN.md#下载) | 支持 Vulkan 1.3 的驱动和加载器，打开窗口还需要 X11 |
| macOS 26 或更新版本，Apple 芯片 | [从源码编译开发预览版](install.zh-CN.md#macos) | 本机通过 MoltenVK 运行。签名、公证和分发到其他 Mac 尚未验证。 |

## 选择运行目标

用 `--target native` 在 CPU 上执行支持的计算循环，无需 Vulkan。默认目标是 `vulkan`。VG 没有 CUDA 目标，也没有直接使用 Metal 的目标。

| 能力 | `native` | `vulkan` |
|---|---|---|
| 标量运算、数组、筛选、扫描和归约 | 支持 | 支持 |
| 在 `cpu` 函数里使用向量和矩阵 | 支持 | 支持 |
| 在 `gpu` 函数里使用 `vec2`、`vec3`、`vec4` | 支持 | 支持 |
| 在 `gpu` 函数里使用 `mat4`、`ivec2` | 不支持 | 支持 |
| 图像、网格、光栅化和窗口 | 不支持 | 支持 |
| 调用 C 和 C++，向 C++ 宿主导出函数 | 支持 | 支持 |

构建前可以按目标检查程序。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。

```powershell
.\vg check examples/simulation/thermal/main.vg --target native
.\vg check examples/simulation/thermal/viewer.vg --target vulkan
```

两个入口使用同一套模拟代码，查看器还要画出结果。[`vg check`](cli.zh-CN.md#check) 检查代码时不打开设备，无法确认本机驱动能否运行这个程序。

## 当前限制

- `int` 和 `float` 都是 32 位。数组可以有一到三维。详见[类型](compute.zh-CN.md#类型)和[目标能力](spec.zh-CN.md#s11)。
- [VS Code 扩展](editor.zh-CN.md)提供诊断、补全和跳转。VG 没有内置调试器或包管理器。可以用 [GPU 调试器](graphics.zh-CN.md#与-gpu-调试器一起使用)查看一帧的绘制过程。
- [从 C++ 宿主调用 VG](interop.zh-CN.md#从-c-调用-vg) 需要从源码编译 VG。从 VG 调用 C 或 C++ 需要自备 C 和 C++ 编译器。

## 常见问题

### 没有显卡，能绘制吗？

绘制需要 Vulkan 实现，即使加了 `--headless` 也一样。在 Ubuntu 22.04 或更新版本上，可以安装 `mesa-vulkan-drivers`，通过 llvmpipe 在 CPU 上运行 Vulkan。下面的命令把最后一帧保存到当前目录的 `preview.png`。

```sh
./vg run examples/graphics/live.vg -- --device llvmpipe --headless --frames 2
```

### 两种目标的数值结果应该完全一样吗？

在规定的数值范围内，整数结果必须相同。浮点数并行求和时，加法的分组方式可能不同，从而影响舍入结果。请根据计算的特点选择误差容限。详见[数值规则](spec.zh-CN.md#s3)。

### 报告问题时要提供哪些信息？

可以先查[错误编号](errors.zh-CN.md)。在 [GitHub Issues](https://github.com/Kaiyao-Ge/vg-api/issues) 中附上能复现问题的小程序、完整命令、预期结果、实际结果、操作系统和 `vg --version` 的输出。自行编译的版本还请注明提交号，使用 Vulkan 时请注明设备和驱动版本。
