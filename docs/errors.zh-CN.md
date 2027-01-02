# 错误与排查

[English](errors.md)

VG 的错误以编号开头，并指向源码。编译时能够确定的错误在编译时报告，其余在运行时报告。

```text
VG E0201  GPU array index out of bounds (index 4, length 4)
  step.vg:3:27 in step()
            if (i>0) dst[i] = src[i+delta];
                              ^
  frame 2
  iteration 3
  called from app.vg:4:5 in run()
  called from app.vg:13:9 in main()
```

依次是编号和原因、源码位置、帧号、迭代号、CPU 上的调用位置。行、列和帧号从 1 开始，迭代号、像素坐标和顶点序号从 0 开始。

## 错误何时报告

GPU 上的错误不一定在出错的那次调用就报告，但一定在结果可见之前报告，即在 CPU 读取结果、打印、显示画面、进入下一帧、调用原生函数、返回 C++ 和程序结束之前。出错之前已经完成的输出保留，之后的输出不会出现。

多次迭代同时出错时，只报告其中一个，不保证是编号最小的那个。

## 错误编号

### E0101 语法、名称或类型不正确

看插入符指向的位置。单独检查被导入的文件时，如果报 `Expected cpu void main()`，请[检查导入它的程序](cli.zh-CN.md#check)。

### E0102 目标不支持用到的能力

绘制以及在 `gpu` 函数中使用 `mat4` 或 `ivec2` 都需要 `--target vulkan`。两个目标的 `cpu` 和 `gpu` 函数都支持浮点向量。如果在 Vulkan 上仍报错，请检查具体操作。例如，[`srgb8` 图像](graphics.zh-CN.md#图像)可以作为绘制目标，但计算循环不能写入它的像素。

### E0103 修改了只读形参，或重复借出

形参写 `T& x`，实参写 `&x`。同一次调用不能用 `&` 把一个对象借出两次，例如 `f(&a, &a)`。

### E0201 下标越界

先判断范围：

```cpp
float left = x > 0 ? a[y, x-1] : 0;
```

条件表达式和 `if` 只执行选中的分支，`&&` 和 `||` 在左侧已能决定结果时跳过右侧，因此都可以保护下标。编译器通常能证明这样的访问安全，省去检查。

### E0202 长度、形状或容量不符

检查两路输入是否等长、目标是否够大。VG 不会按较短的一方截断：

```cpp
gpu float combine(Array<float> a, Array<float> b) { return dot(a, b); }  // 长度不同时为 E0202
```

循环的每次迭代都读或写 `b[i]`，而一维数组 `b` 的长度小于迭代次数时，在循环开始之前报告 `E0202`。如果长度或迭代次数要等 GPU 算出，例如来自筛选的结果，就在越界的那次访问报告 `E0201`。在 `native` 上，`sum` 等归约的结果在循环开始之前已经算出，用它作迭代次数时仍报告 `E0202`。`exclusive(a, &b)` 的 `b` 太短时也按这两种情况报告。

### E0203 两次迭代写入同一个元素

```cpp
gpu void count(Array<int> keys, Array<int>& bins) {
    parallel for (int i : range(keys.length())) bins[keys[i]] += 1;  // 有重复的键时为 E0203
}
```

`+=` 分为读取、相加和写入三步。两次迭代写同一元素就会冲突，即使写入的值相同或写的是不同字段。要按桶累加，请用 `scatterAdd`。

```cpp
gpu void count(Array<int> keys, Array<int>& bins) {
    scatterAdd(keys, 1, &bins);
}
```

要按桶累加 `float` 的值，用 [groups.vg](library.zh-CN.md#groups) 的 `sumByKey`。其他情况下，让每个元素只由一次迭代写入。

在 GPU 入口中把筛选结果写回输入，例如 `a = filter(a, keep);`，也报告 `E0203`。请把结果写入另一个数组。

### E0301 原生函数报告失败

看消息中的原因，例如文件不存在。

### E0302 原生调用重复借用同一个数组并写入

先复制一份再传入。

## 警告

### W0101 `steady` 无法沿用结果

编译会继续。如果每次调用都必须执行，删掉 `steady` 即可。如果希望在循环中沿用结果，把变量声明移到循环外，在循环内把函数返回值直接赋给该变量。参见[沿用结果的条件](spec.zh-CN.md#steady)。程序运行时每次没有沿用的原因，见[沿用上一次结果](performance.zh-CN.md#steady)。

## 其他问题

| 现象 | 处理 |
|---|---|
| 文件夹属于另一个程序，构建被拒绝 | 见[输出文件夹](cli.zh-CN.md#output) |
| 画面全黑或全白 | 检查图像的 alpha。新图像的四个分量都是 0，先 `clear(a, vec4(0,0,0,1))` |
| 三角形不见了 | 去掉 `front(...)`，看是否顶点次序相反。检查深度图像是否每帧都清为 1 |
| 结果正确但很慢 | 用 `--dump-plan` 和 `VG_PROFILE=1` 查看，见[性能与存储](performance.zh-CN.md) |
| 输出 `VG compiler error`，退出码为 3 | 编译器自身的错误。请附上源文件报告 |
