# 编程模型

[English](model.md)

在 VG 里，你用代码描述值怎样变化。`cpu` 函数控制程序的执行，可以调用 `gpu` 函数并行更新数组，再把结果交给下一步计算或绘制。编译器分析每一步读写哪些数据，运行时负责安排存储、传输和等待。并行循环在哪里执行取决于[运行目标](support.zh-CN.md)。

## 什么时候用 VG

如果能说清每个元素要做什么，通常就能用 VG 的并行循环来写。例如[流体模拟](../examples/simulation/fluid/README.zh-CN.md)每次迭代更新一个网格单元的压力，[粒子模拟](../examples/simulation/flow/main.vg)每次迭代更新一个粒子，再用同一个数组绘制。

如果每一项都要用到前一项的新值，可以写顺序循环，或看看[前缀和](compute.zh-CN.md#整组运算)等整组运算是否适用。GPU 工作组、屏障和命令缓冲区由 VG 管理。如果需要直接控制它们，可以把这部分工作留在 [C++ 宿主程序](interop.zh-CN.md)里，其他计算再调用 VG。

## 循环开始时的快照

把下面的程序保存为 `shift.vg`。第一个元素保持不变，其余元素都取左邻居的值再加一。

```cpp
gpu void shift(Array<int>& a) {
    parallel for (int i : range(a.length()))
        if (i > 0) a[i] = a[i-1] + 1;
}

cpu void main() {
    Array<int> a = {10, 20, 30, 40};
    shift(&a);
    for (int i = 0; i < a.length(); ++i) print(a[i]);
}
```

```text
10
11
21
31
```

第一条命令在 CPU 上运行，第二条使用 Vulkan 1.3。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。

```powershell
.\vg run shift.vg --target native
.\vg run shift.vg
```

两种目标下，数组都从 `[10, 20, 30, 40]` 变成 `[10, 11, 21, 31]`。

| 下标 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 进入循环时 | 10 | 20 | 30 | 40 |
| 计算过程 | 保留 10 | 10 + 1 | 20 + 1 | 30 + 1 |
| 循环结束后 | 10 | 11 | 21 | 31 |

即使迭代 1 已经把 `11` 写入 `a[1]`，迭代 2 从那里读到的仍是 `20`。每次迭代能看到循环开始时的值和自己已经写入的值。下一步计算看到的是合并各次修改后的结果。如果换成从左到右的顺序循环，新值就会一路传下去，得到 `[10, 11, 12, 13]`。

两次迭代写同一个数组元素会报 [E0203](errors.zh-CN.md#e0203-两次迭代写入同一个元素)，即使写入的值相同也一样。要把多个值加到同一个元素上，用 `scatterAdd`。

## 一帧中的数据流

以[教程](tutorial.zh-CN.md)第 9 节为例。每一帧里，CPU 按照下面的顺序调用函数。

| 调用 | 读写的数据 |
|---|---|
| `move(&dots, deltaTime())` | 每次迭代写入一个粒子的新位置和速度。`&` 允许函数修改 `dots`。 |
| `draw(dots, &picture)` | 绘制时读取更新后的位置，用遍历[片元](graphics.zh-CN.md#实例)的 `parallel for` 把光点叠加到图像上。 |
| `present(picture)` | 把画好的图像显示在窗口中，或作为离屏运行的输出。 |

使用 Vulkan 时，`move` 返回后 GPU 可能还在计算。VG 安排先更新再绘制，粒子数据无需传回 CPU。

先让教程中的程序运行两帧。然后在调用 `move` 后插入 `print(dots[0].at.x);`，再运行一次。

```powershell
.\vg run demo.vg -- --headless --frames 2
```

统计摘要里的 `host_reads` 从 0 变成了 2，因为现在 CPU 每帧都要读取一次粒子位置，[可能要等待 GPU](compute.zh-CN.md#哪些操作会等待-gpu) 完成更新。

## 语言保证与优化

| 程序可以依赖的保证 | 实现可以选择的做法 |
|---|---|
| 执行 `Array<int> b = a;` 后，修改 `a` 不影响 `b`。 | 先共用存储，等写入需要单独一份时再复制。 |
| 每次迭代都遵守[快照规则](spec.zh-CN.md#s6)。 | 读取邻居时保留新旧两个版本，每次迭代只读写自己的元素时可以原地更新。 |
| 后续读取能看到上一步计算的结果。 | 在安全的情况下[合并循环](performance.zh-CN.md#哪些步骤会合并)，把中间值保存在每次迭代的局部变量中。 |
| 执行 `x = f(g())` 时，即使 `x` 标有 [`steady`](spec.zh-CN.md#steady)，也要执行 `g()` 和相应的检查。 | 如果 `f` 没有其他对外影响，且输入和目标仍与上次相同，可以[沿用上一次结果](performance.zh-CN.md#steady)。 |

运行 `.\vg check shift.vg --plan`。从[派发计划](cli.zh-CN.md#explain)的 `versions` 可以看到，循环读 `a`、写 `vgNext_a`，策略是 `overwrite`。迭代 0 可以把第一个元素的旧值写入结果，不必提前复制整个数组。在 Vulkan 上[测量一次运行](performance.zh-CN.md#测量)，可以看到实际传输量和等待 GPU 的调用次数。
