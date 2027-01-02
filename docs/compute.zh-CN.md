# 计算

[English](compute.md)

使用 `--target native` 可以在 CPU 上运行计算循环。两种目标的 `cpu` 和 `gpu` 函数都支持 `vec2`、`vec3`、`vec4`。在 `native` 上，`mat4` 和 `ivec2` 只能用于 `cpu` 函数。详见[运行目标对照表](cli.zh-CN.md#目标)和[语言规范](spec.zh-CN.md)。

## 函数和执行位置

| 写法 | 含义 |
|---|---|
| `cpu` 函数 | 在 CPU 上运行。可以调用其他 `cpu` 函数、GPU 入口和只计算数值的 `gpu` 函数 |
| `gpu` 函数，含 `parallel for` 或整组运算 | GPU 入口。通常写成 `gpu void`，也可以返回数组或归约的结果 |
| `gpu` 函数，返回一个值，其中没有 `parallel for` 和整组运算 | 元素函数。GPU 循环对每个元素调用它，CPU 也可以直接调用 |
| `extern cpu` 函数 | 用 C 或 C++ 实现，见[与 C 和 C++ 互相调用](interop.zh-CN.md) |

一次调用可能需要多次派发。VG 也能把[多次调用的计算](performance.zh-CN.md#哪些步骤会合并)合并成一次派发。

同名函数可以有不同的形参类型。只涉及 `float` 的 `gpu` 函数也接受向量，逐分量计算。返回类型或形参类型写 `auto` 时，按每次调用的实参类型确定。`operator+`、`operator-`、`operator*`、`operator/` 为自己的结构体定义运算：

```cpp
struct Dual { float x; float d; };
gpu Dual operator*(Dual a, Dual b) { return {a.x*b.x, a.x*b.d + a.d*b.x}; }
gpu Dual operator+(Dual a, Dual b) { return {a.x + b.x, a.d + b.d}; }
gpu auto cube(auto x) { return x*x*x; }

cpu void main() {
    Dual y = cube(Dual{3, 1}) + Dual{1, 0};
    print(y.x);
    print(y.d);
}
```

```text
28
27
```

## 类型

| 类型 | 说明 |
|---|---|
| `int`、`float` | 32 位整数和单精度浮点。`int` 自动转换为 `float`，反向写 `int(x)` |
| `bool` | 条件和比较的结果。可以作局部变量和返回值，不能作形参、字段、全局变量或数组元素 |
| `vec2`、`vec3`、`vec4`、`mat4` | 浮点向量和矩阵。分量用 `v.x`、`v.rgb` 等选取。`mat3` 是库中的结构体 |
| `struct` | 字段为数值或矩阵的记录。组合记录可含数组和其他记录，可作为 GPU 入口的参数 |
| `Array<T>`、`Array<T,2>`、`Array<T,3>` | 一至三维数组 |
| `Image<T>`、`Images<T>`、`Depth`、`Mesh<V>` | 图像、多层图像、深度图像、网格，见[图形](graphics.zh-CN.md) |
| `string` | 只在 CPU 上使用的字符串 |

`const int size = 16;` 为常量起名，写在函数外。它可以用于其他常量和全局数组的长度。

浮点结果的末位可能随写法和设备变化。VG 允许目标把一次乘法和紧接着的加法合成一条指令，见[规范第 3.1 节](spec.zh-CN.md#s3)。因此，多加一项值为零的乘积，结果也不一定逐位相同。下面两行中 `zero[i]` 全是 0，`a[i]` 和 `b[i]` 在有的设备上有一部分元素末位不同。同一次运行里的两处结果需要逐位相同时，用同一个表达式来算。不同设备、不同目标之间，末位仍可能不同。

```vg
a[i] = x[i] + 0.1 * (1.0 - x[i]);
b[i] = x[i] + 0.1 * ((1.0 - x[i]) + 4.0 * zero[i]);
```

## 数组

```cpp
Array<int> table = {1, 2, 3};  // 全局数组，在整个运行期间保留
Array<float> field(1024);      // 1024 个零

cpu void main() {
    int n = 100;
    Array<float,2> local(n, 2*n);  // CPU 函数里的长度可以在运行时决定
    Array<int> copy = table;       // 独立的值
    copy[0] = 9;
    print(table[0]);
    print(local.length());
    print(local.length(1));
    print(field.length());
}
```

```text
1
20000
200
1024
```

- 数组、图像和网格按值赋值、传参和返回。实际的复制推迟到修改时，需要时才进行。
- 数组形参默认只读。要修改时，形参写 `Array<int>& a`，实参写 `&a`。同一次调用可以写 `step(a, &a)`，只读形参保持调用时的内容。
- 二维写 `a[y,x]`，三维写 `a[z,y,x]`，最后一维在内存中连续。`reshape(a,h,w)` 和 `flatten(p)` 在 CPU 上转换形状。
- 编译器能证明安全的下标省去检查。[运行时判断](cli.zh-CN.md#explain)也可以一次确认整个循环的访问安全，其余访问逐次检查。

## 并行循环

```cpp
parallel for (int i : range(n)) { ... }
parallel for (int y, int x : range(h, w)) { ... }
parallel for (int z, int y, int x : range(d, h, w)) { ... }
```

- 各次迭代没有先后次序。每次迭代读到循环开始时的内容和自己写入的结果，看不到其他迭代写入的结果。
- 循环体可以使用 `if`、`for`、`while` 和局部变量，可以调用元素函数。局部变量不能是数组。
- 直接写在并行循环中的 `continue` 结束当前迭代。`break` 只能用来退出循环体里的 `for` 或 `while`，不能退出并行循环，否则报告 `E0101`。
- 两次迭代写同一个元素报告 `E0203`，即使写入的值相同。`bins[key[i]] += 1` 遇到重复的键也报错，应改用 `scatterAdd`。

一个 GPU 入口可以包含多个循环、整组运算和局部数组，它们按源码顺序生效：

```cpp
gpu void normalizeRows(Array<float,2>& a) {
    Array<float> total(a.length(0));
    parallel for (int y : range(a.length(0))) {
        float s = 0;
        for (int x = 0; x < a.length(1); ++x) s += a[y,x];
        total[y] = s;
    }
    parallel for (int y, int x : range(a.length(0), a.length(1))) a[y,x] /= total[y];
}

cpu void main() {
    Array<float,2> a(2, 3);
    a[0,0] = 1; a[0,1] = 3; a[1,2] = 5;
    normalizeRows(&a);
    print(a[0,1]);
    print(a[1,2]);
}
```

```text
0.75
1
```

更大的例子可以看 [GPT-2](../examples/compute/gpt/README.zh-CN.md) 的 [layers.vg](../examples/compute/gpt/layers.vg)。`linear` 每次迭代计算一个位置的一个输出通道，内层循环沿输入通道累加。原权重按输入通道连续存放，转置副本按输出通道连续存放。

## 整组运算

整组运算写在 GPU 入口中，也可以写在返回标量或数组的 `gpu` 函数中。

| 写法 | 结果 |
|---|---|
| `map(a, f, k...)` | 每个元素为 `f(a[i], k...)` |
| `map(a, b, f, k...)` | 每个元素为 `f(a[i], b[i], k...)`，两个数组的形状必须相同 |
| `filter(a, p, k...)` | 保留满足 `p(a[i], k...)` 的元素，顺序不变 |
| `scan(a)` | 前缀和，第 `i` 项是第 0 至 `i` 项之和 |
| `sum(a)`、`min(a)`、`max(a)`、`dot(a, b)` | 和、最小值、最大值、内积 |
| `scatterAdd(keys, values, &bins)` | 对每个 `i` 执行 `bins[keys[i]] += values[i]`，合并重复的键。`values` 也可以是一个整数 |
| `exclusive(a, &b)` | 不含当前项的整数前缀和，写入 `b` 的前 `a.length()` 项 |

它们可以嵌套，例如 `sum(map(filter(a, p), f))`。直接接在一起时，`map` 并入归约的第一次派发，不产生中间数组。完整的规则见[哪些步骤会合并](performance.zh-CN.md#哪些步骤会合并)。

`map` 可以接收 `map` 或 `filter` 的结果，`sum` 和 `scan` 也可以。`min`、`max`、`dot`、`scatterAdd` 和 `exclusive` 可以接收 `map` 的结果。`filter` 的输入必须是数组，`scan` 的结果要先存入数组。

`scatterAdd` 加的是整数。按键把 `float` 的值加起来，用 [groups.vg](library.zh-CN.md#groups) 的 `sumByKey`。它在 `cpu` 代码中调用，返回每一组的和。同一个文件里还有 `countByKey` 和 `groupByKey`，前者数出每一组有几个元素，后者把元素按组排好。

## 有效长度

`filter` 的结果有多少项由数据决定。没有写长度的全局数组可以接收这样的结果：

```cpp
Array<int> numbers(1000);
Array<int> chosen;

gpu bool divides(int x, int k) { return x % k == 0; }
gpu void choose(int k) { chosen = filter(numbers, divides, k); }
gpu void square(Array<int>& a) {
    parallel for (int i : range(a.length())) a[i] = a[i] * a[i];
}

cpu void main() {
    for (int i = 0; i < numbers.length(); ++i) numbers[i] = i;
    choose(300);
    square(&chosen);
    print(chosen.length());
    print(chosen[1]);
}
```

```text
4
90000
```

使用 Vulkan 时，`square` 在 GPU 上直接用 `chosen` 的长度决定工作量。CPU 执行到 `print`，需要这个长度时才等待 GPU。

数组最多能存放的元素个数叫容量。声明时写了长度，容量就是这个长度。没有写长度的全局数组，容量取各次输入中最大的一个，这里是 1000。容量小于输入时，在写入任何元素之前报告 `E0202`。

## 记录中的数组

CPU 函数可以把相关的数组放进一个记录，一起传递和返回：

```cpp
struct Waves { Array<float,2> height; Array<float,2> speed; };

gpu void step(Waves& w) {
    parallel for (int y, int x : range(w.height.length(0), w.height.length(1)))
        w.speed[y,x] -= 0.1 * w.height[y,x];
    parallel for (int y, int x : range(w.height.length(0), w.height.length(1)))
        w.height[y,x] += w.speed[y,x];
}

cpu Waves waves(int size) {
    Array<float,2> flat(size, size);
    return Waves{flat, flat};
}

cpu void main() {
    Array<Waves> pools = {waves(16), waves(32)};
    pools[1].height[8,8] = 1;
    Array<Waves> saved = pools;
    step(&pools[1]);
    print(pools[1].height[8,8]);
    print(saved[1].height[8,8]);
}
```

```text
0.9
1
```

两个水池大小不同。CPU 选中第二个水池，将它借给 `step`。函数仍然只接收一个 `Waves`，保存的快照保留原水位。可以用 `pools[1]=waves(64);` 单独替换它。数量在运行时才确定时，可用 `Array<Waves> pools(n,waves(16));`。初值只求一次，修改一个水池不影响其他水池。

CPU 端可以固定多维数组的前几维。对于 `Array<float,3> layers(8,16,16);`，`layers[2]` 是一个 16 × 16 的矩阵。调用 `clearSurface(&layers[2]);` 只修改这一层，保留其他七层。保存到局部变量得到独立的值。选出的部分不能改变形状，也不能作为 `filter` 的目标。详见[数组前缀](spec.zh-CN.md#s5)。

## 哪些操作会等待 GPU

调用 GPU 入口时，CPU 通常只提交工作，不等它完成。以下操作可能等待 GPU：

- 同一个 `map` 或 `scan` 入口既接收变长目标，又接收固定行时，调用固定行的那次可能读取 GPU 上的有效长度，以便在写入前检查两者是否相等。
- CPU 读取 GPU 写过的数组元素，或者对 GPU 算出的长度和标量做运算、判断、打印。
- CPU 写入自己能直接访问的数组，而前面提交的工作还在使用它。小于 64 KiB 的数组常属于这种情况，见[数组的存储位置](performance.zh-CN.md#数组的存储位置)。
- 读取任何数组的元素、`print`、`present`、`nextFrame()` 和调用 `extern cpu` 函数。前面的计算还有未确认的运行时检查时，它们先等这些计算完成，确认没有错误。
- 调用 GPU 入口，而它要用 GPU 算出的标量来分配临时数组，或者确定多维循环的范围。这两件事由 CPU 完成。
- 提交的工作太多，队列已满，或者未确认的检查、等待回收的存储积累得太多。
- 程序正常结束。

其他情况下，GPU 算出的 `int` 或 `float` 留在显卡上，可以直接传给下一个 GPU 函数，CPU 不必等待。
