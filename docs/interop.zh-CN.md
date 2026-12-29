# 与 C 和 C++ 互相调用

[English](interop.md)

VG 程序可以调用 C 和 C++ 函数，C++ 工程也可以调用 VG 函数。两个方向的绑定代码都由 VG 生成。

## 从 VG 调用 C 或 C++

把下面的程序保存为 `scale.vg`。`extern cpu` 声明告诉 VG 用 C 实现的函数有哪些形参和返回值。

```cpp
extern cpu void twice(inout Array<int> a);
cpu void main() {
    Array<int> values(1);
    values[0] = 21;
    twice(values);
    print(values[0]);
}
```

在 `scale.c` 中实现它。`vg_native.h` 由编译器根据声明生成：

```c
#include "vg_native.h"
int32_t vg_ext_twice(vg_context* ctx, int32_t* a, int32_t n) {
    (void)ctx;
    for (int32_t i = 0; i < n; ++i) a[i] *= 2;
    return 0;
}
```

```powershell
.\vg run scale.vg --native scale.c --target native
```

结果为 `42`。`--native scale.c` 指定要加入的 C 源文件，`--target native` 则让 VG 循环在 CPU 上执行。`run` 和 `build` 用 C 编译器编译 C 源文件和 VG 的支持代码，再用 C++ 编译器链接动态库。可通过 `CC` 和 `CXX` 指定接受 GCC 选项的编译器。编译 C++ 源文件需要 C++20。

| VG 形参 | C 函数得到 |
|---|---|
| `int`、`float` | `int32_t`、`float` |
| `string` | 以 NUL 结尾的 UTF-8 `const char*` |
| `in Array<T>` | 只读指针和长度 |
| `out Array<T>` | 可写指针和长度，内容已清零 |
| `inout Array<T>` | 带有当前内容的可写指针和长度 |

- C 函数返回状态码。0 表示成功。`return vg_error(ctx, "原因");` 使 VG 程序以 `E0301` 结束，数组不会被改动。
- VG 函数的返回值通过最后一个指针参数写出。
- 指针只在这次调用期间有效。函数不能保留指针，也不能抛出 C++ 异常。
- C++ 实现写在 `extern "C"` 中。

完整规则见[规范第 9 节](spec.zh-CN.md#s9)。

<a id="abi"></a>
### 检查原生实现

```powershell
.\vg emit scale.vg --abi --out build/headers
.\vg check scale.vg --native scale.c
```

`emit --abi` 只收集声明，可以使用没有 `main` 的接口文件。它在 `--out` 目录中覆盖两个同名文件。头文件 `vg_native.h` 列出源文件及其导入中的全部 `extern cpu` 原型。`vg_native.def` 为每个声明写一行 `VG_NATIVE(符号名)`。标准库符号以 `vg_lib_` 开头，用户符号以 `vg_ext_` 开头。启动器按这份列表注册服务。普通模块仍按选定的导出及其依赖生成自己的头文件。

`check` 需要程序入口或 `--export`。指定 `--native` 后，它还会调用 C 编译器检查 `.c` 文件，调用 C++ 编译器检查其他源文件，均使用 `-fsyntax-only`。三个接受 `--native` 的命令都会强制每个源文件包含生成的头。过去漏含头的实现现在可能报错，例如把首个参数 `vg_context*` 写成了 `void*`。

这一步能发现互相冲突的声明。C++ 实现漏写 `extern "C"` 时，形参类型不同的函数可能成为另一个重载。缺少定义或多个文件重复定义同一函数也可能通过语法检查。请用 `build` 验证链接。

## 从 C++ 调用 VG

以下例子用 VG 更新一个数组，用 C++ 准备输入和读取结果。`field.vg`：

```cpp
gpu void warm(Array<float>& field, float amount) {
    parallel for (int i : range(field.length())) field[i] += amount;
}
gpu float total(Array<float> field) { return sum(field); }
cpu float average(Array<float> field) { return total(field) / field.length(); }
```

`CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.25)
project(app LANGUAGES CXX)
add_subdirectory("${VG_ROOT}" vg EXCLUDE_FROM_ALL)
add_executable(app main.cpp)
vg_add_module(app field.vg warm average)
```

`main.cpp`：

```cpp
#include "vg_module.hpp"

int main() {
    vg::run({}, [](vg::Module& sim) {
        std::vector<float> field{1, 2, 3};
        sim.warm(field, 10);
        std::cout << sim.average(field) << '\n';
    });
}
```

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DVG_ROOT=D:/vg
cmake --build build
.\build\app.exe
```

结果为 `12`。`VG_ROOT` 是已经[编译好](install.zh-CN.md#从源码编译)的 VG 仓库。下载的版本不能代替它，因为其中没有 CMake 文件和运行时的 C++ 源码。加 `-DVG_TARGET=native` 在 CPU 上运行同一个模块。宿主程序可以用 GCC、MSVC 或 Apple Clang 编译。在 Linux 或 [Mac 开发环境](install.zh-CN.md#macos)中把 `VG_ROOT` 改为本地仓库路径，执行 `./build/app`。使用窗口时请在主线程调用 `vg::run`。

### 参数和返回值

- 导出函数可以是 `cpu` 函数，也可以是 `gpu void` 入口。形参为 `int`、`float` 和它们的一维数组，返回值为标量或 `void`。
- 数组传 `std::vector` 或 `std::span`。只读形参接受常量，可写形参在函数返回前写回。
- 数组不能为空。同一个数组可以同时作只读实参和一个可写实参，只读的一方保持调用前的内容。部分重叠的范围会报错。
- VG 报告错误时抛出 `std::runtime_error`。捕获之后可以继续使用同一个模块。失败调用不会回写宿主传入的可写区间。已经完成的 VG 全局修改和外部副作用可能保留。

### 跨调用保留数组

普通数组每次调用都会传给 VG。多次使用同一份数据时，让它留在 VG 中：

```cpp
auto field = sim.array(input);              // 复制一次
for (int i = 0; i < 100; ++i) sim.warm(field, 1);
std::vector<float> result = sim.values(field);  // 取回
```

`sim.array<float>(n)` 建立 `n` 个零。每次 `vg::run` 都独立初始化全局变量。两个同时存在的会话可以交替调用同一模块，但常驻数组只属于创建它的会话。

### 选项

`vg::run` 的第一个参数是 `vg::Options`：

| 字段 | 作用 |
|---|---|
| `device` | Vulkan 设备名称的一部分 |
| `storage` | 数组的存储位置，默认 `"mapped"`，见[性能与存储](performance.zh-CN.md#数组的存储位置) |
| `mode` | `vg::Mode::Compute`、`Offscreen` 或 `Window` |
| `frames`、`width`、`height` | 帧数上限、窗口尺寸 |
| `report` | 为真时在结束时打印统计 |
| `onImage` | 离屏绘制结束时收到最后一帧的宽、高和像素 |

模块需要绘制时，在 `while (sim.nextFrame())` 中调用导出的绘制函数。[thermal](https://github.com/Kaiyao-Ge/vg-api/blob/main/examples/simulation/thermal/main.cpp) 是带有绘制、命令行和文件输出的完整工程。

### 注意

- `vg_add_module` 使用 `build/vg/` 中的编译器，因此要先编译 VG。
- 程序运行时读取构建文件夹中的 `<目标名>.vg/`，请将程序库和数据一起保留在这里。重新启动宿主前，可以替换为目标相同、导出函数和可达外部函数签名相同的新模块。接口变化时须重新编译宿主。
- `extern cpu` 函数由 C++ 工程直接定义，签名见生成的 `vg_native.h`。
- 一个 CMake 目标使用一个模块。模块可以导入多个 `.vg` 文件。
