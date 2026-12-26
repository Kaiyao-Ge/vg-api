# 错误与排查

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

| 编号 | 原因 | 常见的改法 |
|---|---|---|
| `E0101` | 语法、名称或类型不正确 | 看插入符指向的位置 |
| `E0102` | 所选目标不支持用到的能力 | 图形和 GPU 函数中的向量需要 `--target vulkan` |
| `E0103` | 修改了只读形参，或同一对象被借出两次 | 形参写 `T& x`，实参写 `&x` |
| `E0201` | 下标越界 | 先判断范围，如 `if (i + 1 < a.length())` |
| `E0202` | 长度、形状或容量不符 | 检查两路输入是否等长、目标是否够大 |
| `E0203` | 两次迭代写入同一个元素 | 累加改用 `scatterAdd`，或让每个元素只由一次迭代写入 |
| `E0301` | 原生函数报告失败 | 看消息中的原因，例如文件不存在 |
| `E0302` | 一次原生调用重复借用同一个数组并写入 | 先复制一份再传入 |

## 错误何时报告

GPU 上的错误可以晚一些发现，但一定在结果可见之前报告：在 CPU 读取结果、打印、显示画面、进入下一帧、调用原生函数、返回 C++ 和程序结束之前。出错之前已经完成的输出保留，之后的输出不会出现。

多次迭代同时出错时，报告其中一个，不保证是编号最小的。

## 例子

### 重复的键

```cpp
gpu void count(Array<int> keys, Array<int>& bins) {
    parallel for (int i : range(keys.length())) bins[keys[i]] += 1;  // E0203
}
```

`+=` 是读取、相加、写入三步，两次迭代同时写一个桶时结果不确定，因此报错。改为：

```cpp
gpu void count(Array<int> keys, Array<int>& bins) {
    scatterAdd(keys, 1, &bins);
}
```

### 长度不同

```cpp
gpu float combine(Array<float> a, Array<float> b) { return dot(a, b); }  // 长度不同时为 E0202
```

VG 不会按较短的一方截断。

### 边界

```cpp
float left = x > 0 ? a[y, x-1] : 0;
```

条件表达式、`if`、`&&` 和 `||` 只执行选中的一侧，因此可以保护下标。这样的访问通常能在编译时证明安全，不再检查。

## 其他问题

| 现象 | 处理 |
|---|---|
| 文件夹属于另一个程序，构建被拒绝 | 见[输出文件夹](cli.md#output) |
| 画面全黑或全白 | 检查图像的 alpha。新图像的四个分量都是 0，先 `clear(a, vec4(0,0,0,1))` |
| 三角形不见了 | 去掉 `front(...)`，看是否顶点次序相反。检查深度图像是否每帧都清为 1 |
| 结果正确但很慢 | 用 `--dump-plan` 和 `VG_PROFILE=1` 查看，见[性能与存储](performance.md) |
| 输出 `VG compiler error`，退出码为 3 | 编译器自身的错误。请附上源文件报告 |
