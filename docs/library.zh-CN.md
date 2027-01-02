# 库参考

[English](library.md) · [数值](#数值) · [向量和矩阵](#向量和矩阵) · [数组](#数组) · [图像](#图像) · [绘制](#绘制) · [帧和输出](#帧和输出) · [groups.vg](#groups) · [system.vg](#system) · [image.vg](#image) · [input.vg](#input)

本页列出语言自带的函数和标准库 `lib/` 中的函数。数值函数和图形函数自动可用，[groups.vg](../lib/groups.vg)、[system.vg](../lib/system.vg)、[image.vg](../lib/image.vg)、[input.vg](../lib/input.vg) 需要导入。路径相对于写有 `import` 的文件。例如，把 `demo.vg` 放在仓库根目录或解压得到的 `vg` 文件夹里，就可以在 `demo.vg` 中这样写。

```cpp
import "lib/image.vg";
```

签名中 `F` 表示 `float` 或任意一种浮点向量，`V` 表示浮点向量，`T` 表示元素或像素类型。对向量，数值函数逐分量计算，可以混用一种向量和 `float`。需要 `float` 的位置可以写整数。

形参写作 `Image<float>& a` 时，传入 `&a`。[原生函数](interop.zh-CN.md)用 `in` 表示读取数组，用 `out` 表示填充数组。两种情况都直接传入数组名，例如 `readFloats(path, a)`。

除非另有说明，函数在 `cpu` 和 `gpu` 代码中都能使用，但仍受[运行目标](cli.zh-CN.md#目标)限制。两个目标都支持浮点向量。在 `gpu` 函数中使用 `mat4` 或 `ivec2` 需要 `vulkan`。

输入不满足“要求”时结果不确定，运行时不报错。下标越界和长度不符例外，总会报错。

## 数值

### sin, cos, tan

`F sin(F x)`、`F cos(F x)`、`F tan(F x)`。三角函数，角度以弧度计。

### asin, acos

`F asin(F x)`、`F acos(F x)`。反正弦和反余弦。要求 `x` 在 −1 到 1 之间。

### atan

`F atan(F x)`。反正切。

`F atan(F y, F x)`。点 `(x, y)` 的方位角，从 −π 到 π。要求两者不同时为零。

### exp, log, log2

`F exp(F x)`、`F log(F x)`、`F log2(F x)`。指数、自然对数、以 2 为底的对数。对数要求 `x > 0`。

### pow

`F pow(F x, F y)`。`x` 的 `y` 次方。要求 `x > 0`，或 `x` 为 0 且 `y > 0`。整数次方可以直接写乘法。

### sqrt

`F sqrt(F x)`。平方根。要求 `x` 不小于 0。

### abs, sign

`F abs(F x)`、`int abs(int x)`、`F sign(F x)`。绝对值。符号，结果为 −1、0 或 1。

### floor, ceil, round, fract

`F floor(F x)`、`F ceil(F x)`、`F round(F x)`、`F fract(F x)`。向下取整、向上取整、最近的整数（一半时向上）、小数部分 `x - floor(x)`。`fract` 的结果总小于 1。

### mod

`F mod(F x, F y)`。`x - y*floor(x/y)`，结果的符号与 `y` 相同。要求 `y` 不为 0。整数用 `%`，它的符号与被除数相同。

### min, max, clamp

`F min(F a, F b)`、`F max(F a, F b)`、`F clamp(F x, F low, F high)`。较小值、较大值、截断到 `low` 至 `high`。`clamp` 要求 `low` 不大于 `high`。

`int min(int a, int b)`、`int max(int a, int b)`、`int clamp(int x, int low, int high)`。对整数做同样的运算。

对整个数组求极值，见 [`min(a)` 和 `max(a)`](#sum-min-max-dot)。

### mix

`F mix(F a, F b, F t)`。`a + (b - a)*t`。`t` 可以超出 0 到 1。

### step, smoothstep

`F step(F edge, F x)`。`x < edge` 时为 0，否则为 1。

`F smoothstep(F low, F high, F x)`。从 `low` 到 `high` 由 0 平滑升到 1。要求 `low < high`。

### radians

`F radians(F degrees)`。角度转弧度。

### int, float

`int(x)`、`float(x)`。转换类型。浮点转整数向零截断。`bool` 转换为 0 或 1。`int` 到 `float` 会自动转换。

### dFdx, dFdy, fwidth

`F dFdx(F x)`、`F dFdy(F x)`、`F fwidth(F x)`。片元与右侧、下方相邻片元的差，以及两者绝对值之和。只能用于片元。常用来画宽度固定的线。

## 向量和矩阵

### vec2, vec3, vec4

由分量或较短的向量构造，例如 `vec4(p, 1)`。一个数会复制到全部分量。分量写作 `v.x`、`v.rgb`、`v.zyx`。

### mat4

由四列 `vec4` 构造。`m.x` 至 `m.w` 是各列。

### mat3

`struct mat3 { vec3 x; vec3 y; vec3 z; }`，三个字段是各列，写作 `mat3{x, y, z}`。

### operator*

`vec3 operator*(mat3 m, vec3 v)`、`vec4 operator*(mat4 m, vec4 v)`。写作 `m*v`，用矩阵变换向量。

`mat3 operator*(mat3 a, mat3 b)`、`mat4 operator*(mat4 a, mat4 b)`。乘积 `(a*b)*v` 先用 `b` 再用 `a`。

### dot

`float dot(V a, V b)`。内积。两个数组的内积见[数组](#sum-min-max-dot)。

`int dot(int a, int b)`、`float dot(float a, float b)`。对两个数，`dot(a, b)` 就是 `a*b`。

### length, distance, normalize

`float length(V v)`、`float distance(V a, V b)`、`V normalize(V v)`。长度、距离、同方向的单位向量。`normalize` 要求 `v` 不为零，长度最好在约 1e-18 到 1e18 之间，以免平方时溢出或变成零。数组的长度写作 `a.length()`。

### cross

`vec3 cross(vec3 a, vec3 b)`。叉积，右手系。

### reflect, refract

`V reflect(V v, V n)`。方向 `v` 在法线为 `n` 的表面上反射后的方向。

`V refract(V v, V n, float eta)`。折射后的方向，`eta` 是入射一侧与另一侧的折射率之比。全反射时为零向量。

`n` 应为单位向量，`refract` 的 `v` 也应为单位向量。

### transpose, inverse

`mat3 transpose(mat3 m)`、`mat4 transpose(mat4 m)`。交换矩阵的行和列。

`mat4 inverse(mat4 m)`。求逆矩阵，要求矩阵可逆。

### tangentFrame

`mat3 tangentFrame(vec3 normal)`。第三列为 `normal` 的旋转矩阵，用于在表面周围取方向。要求单位向量。

### rotateY

`vec3 rotateY(vec3 p, float degrees)`。绕 Y 轴旋转，角度以度计。

## 数组

除 `length`、`reshape` 和 `flatten` 外，本节的函数写在 GPU 入口或返回数组、标量的 `gpu` 函数中。`map`、`filter`、`scan` 的结果可以返回，也可以赋给数组。

`map` 可以接收 `map` 或 `filter` 的结果，`sum` 和 `scan` 也可以。`min`、`max`、`dot`、`scatterAdd` 和 `exclusive` 可以接收 `map` 的结果。`filter` 的输入必须是数组，`scan` 的结果要先存入数组。

### length

`int a.length()`、`int a.length(k)`。元素总数、第 `k` 维的长度，`k` 是写出的数字。用于数组和图像。

### map

`map(a, f, k...)`。第 `i` 项为 `f(a[i], k...)`。

`map(a, b, f, k...)`。第 `i` 项为 `f(a[i], b[i], k...)`。两个数组的形状不同时报告 `E0202`。

```cpp
gpu float weigh(float x, float w, float bias) { return w*x + bias; }
gpu float total(Array<float> x, Array<float> w) { return sum(map(x, w, weigh, 0.5)); }

cpu void main() {
    Array<float> x = {1, 2, 3};
    Array<float> w = {4, 5, 6};
    print(total(x, w));
}
```

```text
33.5
```

### filter

`filter(a, p, k...)`。按原顺序保留满足 `p(a[i], k...)` 的元素。结果的长度由 GPU 得出，见[有效长度](compute.zh-CN.md#有效长度)。

### scan

`scan(a)`。前缀和，第 `i` 项是第 0 至 `i` 项之和。用于一维的 `int` 或 `float` 数组。

### exclusive

`void exclusive(a, &b)`。不含当前项的前缀和：`b[0]` 为 0，`b[i]` 是 `a` 的第 0 至 `i-1` 项之和。只用于整数。

`b` 至少要有 `a.length()` 个元素，多出的元素不变。`a` 为空时不写入 `b`。`b` 太短时报错：`a` 的长度在循环开始前已知时为 `E0202`，`a` 是筛选结果时为 `E0201`。

### sum, min, max, dot

`T sum(a)`、`T min(a)`、`T max(a)`、`T dot(a, b)`。全部元素之和、最小元素、最大元素、逐项乘积之和。用于 `int` 或 `float` 数组，维数不限。空数组的 `sum` 和 `dot` 为 0。`min` 和 `max` 的输入长度必须固定且大于零。可以写 `min(map(a, abs))`，不能传入 `filter` 产生的变长数组。

浮点求和的次序由实现决定，因此不同设备算出的结果可能在最后几位上不同。

### scatterAdd

`void scatterAdd(keys, values, &bins)`。对每个 `i` 执行 `bins[keys[i]] += values[i]`，合并重复的键。三者都是一维整数数组，`values` 也可以是一个整数。键越界报告 `E0201`。

```cpp
gpu void count(Array<int> keys, Array<int>& bins) { scatterAdd(keys, 1, &bins); }

cpu void main() {
    Array<int> keys = {2, 0, 2, 2};
    Array<int> bins(3);
    count(keys, &bins);
    print(bins[2]);
}
```

```text
3
```

### reshape, flatten

`reshape(a, h, w)`、`reshape(a, d, h, w)`、`flatten(p)`。把一维数组转换为二维或三维，以及反向转换，元素的次序不变。大小不符时报告 `E0202`。只用于 CPU 代码。

结果与原数组共用同一块存储。转换时不复制元素，也不把元素取回 CPU。如果 `a` 的长度目前只有 GPU 知道，例如它是 `filter` 的结果而 CPU 还没有读过它的长度，`reshape` 要先读出这个长度，CPU 会等待 GPU 一次。

转换之后，两者仍是各自独立的值，改写其中一个不会影响另一个。下面的例子里 `bump` 原地改写 `p` 的每个元素。如果这时 `a` 还保存着原来的元素，VG 会先复制整个数组。例子里的写法改为把结果赋回原数组，`a` 是局部变量或可写形参时，这种写法不复制。

```vg
gpu void bump(Array<int,2>& p) {
    parallel for (int y, int x : range(p.length(0), p.length(1))) p[y,x] += 1;
}

cpu void main() {
    Array<int> a(6);
    Array<int,2> p = reshape(a, 2, 3);
    bump(&p);
    a = flatten(p);
    print(a[5]);
}
```

```text
1
```

## 图像

### sample, tile

`T sample(a, vec2 uv)`、`T tile(a, vec2 uv)`。在四个相邻像素之间插值。`uv` 从左上角的 `(0,0)` 到右下角的 `(1,1)`，先横后纵。`sample` 在图外取边缘的像素，`tile` 把图像向四周重复。

加第三个实参 `float level` 指定级别。不写时，片元按相邻片元的 `uv` 之差选择级别，其他代码使用级别 0。用于循环、顶点和片元。

在片元的条件分支里采样时要写明级别，否则级别不确定。深度图像只能用 `sample`，结果是最近的像素。

### cube

`T cube(m, vec3 direction)`。`m` 是六层正方形图像，依次为 +X、−X、+Y、−Y、+Z、−Z 面。返回从中心沿 `direction` 看到的颜色。可以加第三个实参指定级别。

### mipmaps, level, levels

`a = mipmaps(a);` 返回带全部较小级别的图像，每级的长宽各减半。`a.levels()` 是级别数，`a.level(k)` 是第 `k` 级，可以像图像变量一样读写。只用于 CPU 代码。

### clear

`void clear(a, value)`。把全部像素设为 `value`。用于图像和深度图像，只用于 CPU 代码。

### volume

`T volume(layers, vec3 p)`。把 `Images` 的各层当作立体的切片，在三个方向插值。三个坐标都从 0 到 1，第 `k` 层的中心在 `(k + 0.5)/n`。只读级别 0。只用于 GPU 代码。

### copy

`void copy(Depth z, Image<float>& a)`。把深度图像存入同样大小的 `Image<float, f32>`，例如阴影图的一层 `&shadows[k]`。

### linear

`F linear(F c)`。把按屏幕值（sRGB）选择的颜色换算成线性值。要求各分量在 0 到 1 之间。

## 绘制

### mesh, load

`mesh(vertices)`、`mesh(vertices, indices)`。由 `Array<V>` 和可选的 `Array<int>` 建立网格。索引越界报告 `E0201`。只用于 CPU 代码。

`Mesh<V> m = load("file.bin");` 从文件读取全局网格。

### rasterize

`rasterize(mesh, project, destination)`。网格覆盖的片元，用在 `parallel for (auto f : ...)` 中。`project` 接收一个顶点，返回裁剪空间的 `vec4`。

### instances

`instances(mesh, items, project, payload, destination)`。为数组 `items` 的每一项画一次网格。`project(vertex, item)` 返回位置，`payload(vertex, item)` 返回传给片元的属性值，可以是结构体，也可以是一个数或向量。

`instances(mesh, items, project, payload, view, destination)`。这种写法把 `view` 传给 `project(vertex, item, view)`，传给 `payload` 的实参不变。

### coverage, instance

`coverage(positions, values, destination)`。`rasterize` 和 `instances` 的基础。`positions` 和 `values` 来自同一个网格的顶点：前者是算出位置的 `map`，后者给出交给片元的值，可以是顶点本身，也可以是 `map`。在这样的 `map` 中用 `instance(items)` 取当前实例的那一项。

### front, back

`front(mesh)`、`back(mesh)`。只画正面或背面，写在网格的位置。正面的顶点在屏幕上按逆时针排列。

### target, smooth, depthOnly

`target(a, b, ..., z)`。绘制的目标：若干张图像，最后可以有一个深度图像。`in z` 表示只比较深度。`smooth(a)` 表示每个像素取四个样本。`depthOnly(z)` 与 `target(z)` 相同。全部写法见[绘制](graphics.zh-CN.md#绘制)。

### emit, over, add, discard

`f.emit(value)` 替换像素，`f.over(vec4)` 按预乘 alpha 覆盖，`f.add(vec3)` 相加，`discard` 去掉这个片元。`f.pixel` 是像素中心的坐标。

### ortho, perspective

`mat4 ortho(vec3 eye, vec3 target, vec2 halfSize, float near, float far)`。正交投影，`halfSize` 是画面宽和高的一半。

`mat4 perspective(vec3 eye, vec3 target, float fovY, float aspect, float near, float far)`。透视投影，`fovY` 是完整的竖直视角，以弧度计，`aspect` 是宽除以高。

两者都包含观察变换，坐标为右手系。深度在 `near` 处为 0，在 `far` 处为 1。

### cubeFace

`mat4 cubeFace(vec3 eye, int face, float near, float far)`。从 `eye` 透过立方体第 `face` 面看出去的矩阵。画入 `m[face]` 的点 `p` 由 `cube(m, p - eye)` 取回。绘制时使用 `back(mesh)`，因为立方体的面左右相反。

### shadowTest

`float shadowTest(Depth shadow, mat4 view, vec3 p, vec3 normal)`。位置 `p` 受光的比例，从 0 到 1，取阴影图中 5×5 个像素的平均。`view` 是绘制阴影图时的矩阵。阴影图以外的位置为 1。

`float shadowTest(Images<float> shadows, int k, mat4 view, vec3 p, vec3 normal)`。阴影图是第 `k` 层。

两者只用于 GPU 代码。

## 帧和输出

本节的函数只用于 CPU 代码。

### nextFrame

`bool nextFrame()`。结束上一帧，开始新的一帧。关闭窗口或达到帧数后返回假。

### seconds, deltaTime

`float seconds()`、`float deltaTime()`。第一帧以来的秒数、与上一帧相隔的秒数，第一帧都为 0。离屏时每帧固定前进 1/60 秒。

### present

`void present(a)`。显示图像，每帧至多一次。离屏时它是输出的画面。

### print

`void print(x)`。打印一个整数、浮点数、`bool` 或字符串，然后换行。`bool` 打印为 0 或 1。整数照原样打印。浮点数打印 6 位有效数字，不打印末尾的零，很大或很小的数用科学记数法。

```vg
cpu void main() {
    print(0.1);
    print(1.0);
    print(1.0 / 3.0);
    print(1234567.0);
    print(0.000012345678);
    print(16777217);
}
```

```text
0.1
1
0.333333
1.23457e+06
1.23457e-05
16777217
```

<a id="groups"></a>
## groups.vg

按整数键求和、计数和分组。只用于 CPU 代码。`keys[i]` 是第 `i` 个元素所属的组，取值从 0 到 `groups - 1`，超出这个范围报告 `E0201`。`groups` 至少为 1，否则报告 `E0202`。输入可以是 `filter` 的结果，结果里没有元素也可以。

### countByKey

`Array<int> countByKey(Array<int> keys, int groups)`。结果的第 `k` 项是键为 `k` 的元素个数。

### sumByKey

`Array<float> sumByKey(Array<int> keys, Array<float> values, int groups)`、`Array<int> sumByKey(Array<int> keys, Array<int> values, int groups)`。结果的第 `k` 项是所有 `keys[i] == k` 的 `values[i]` 之和，没有元素的组为 0。`keys` 和 `values` 的长度必须相同，否则 `float` 的值报告 `E0301`，`int` 的值报告 `E0202`。

```cpp
import "lib/groups.vg";

cpu void show() {
    Array<int> keys = {2, 0, 2, 1, 0};
    Array<float> values = {1.5, 2.5, 4.0, 8.0, 16.0};
    Array<float> sums = sumByKey(keys, values, 3);  // 18.5、8、5.5
    Array<int> counts = countByKey(keys, 3);        // 2、1、2
}
```

`float` 的值按块相加，每块 `max(256, groups)` 个元素，各块的和最后再加到一起，因此和的最后几位可能与顺序循环的结果不同。一块由一个线程相加。所以组数达到几千以上时，GPU 的一个线程要执行很长的循环，这次调用会慢很多。调用时要读 `keys` 的长度。如果这个长度目前只有 GPU 知道，CPU 会等待 GPU 一次。

`int` 的值用 `scatterAdd` 相加。

### Groups, groupByKey

`Groups groupByKey(Array<int> keys, int groups)`。把元素按组排好。结果里有两个 `int` 数组。`order` 一组接一组地列出元素的下标，同一组内保持输入的次序。`starts` 有 `groups + 1` 项。第 `k` 组的元素是 `order[starts[k]]` 到 `order[starts[k + 1] - 1]`。

`gpu void` 函数可以把这个结果作为形参，对每一组执行一个循环。

```cpp
import "lib/groups.vg";

// 每一组里最大的值。值不能为负。
gpu void largest(Groups g, Array<float> values, Array<float>& result) {
    parallel for (int k : range(result.length())) {
        float best = 0.0;
        for (int j = g.starts[k]; j < g.starts[k + 1]; ++j) best = max(best, values[g.order[j]]);
        result[k] = best;
    }
}

cpu void show() {
    Array<int> keys = {2, 0, 2, 1, 0};
    Array<float> values = {1.5, 2.5, 4.0, 8.0, 16.0};
    Groups g = groupByKey(keys, 3);  // order 为 1、4、3、0、2，starts 为 0、2、3、5
    Array<float> result(3);
    largest(g, values, &result);     // 16、8、4
}
```

`groupByKey` 按 `groups - 1` 的每一个二进制位把全部元素排一遍，例如 1,000 组要排 10 遍。如果 `keys` 的长度目前只有 GPU 知道，CPU 会等待 GPU 一次。

<a id="system"></a>
## system.vg

只用于 CPU 代码。读写失败时程序以 `E0301` 结束。

### argumentCount, argument

`int argumentCount()` 返回程序参数个数。`string argument(int i)` 读取第 `i` 个参数，索引从 0 开始，越界报 `E0301`。启动器会去掉可执行文件名、`--device` 和 `--storage` 及其参数值，还有 `--headless`。调用这两个函数中任意一个的程序会收到其余参数，包括 `--frames` 和 `--size`，由程序自行决定帧数上限和尺寸。

### parseInt, intString

`int parseInt(string text)`、`string intString(int value)`。整数与字符串的转换。`parseInt` 只接受十进制数字和前面的负号，其他文字报错。

### startsWith

`int startsWith(string text, string prefix)`。`text` 以 `prefix` 开头时返回 1。它只比较开头。判断两个字符串是否相同，直接写 `a == b` 或 `a != b`，见[类型表](spec.zh-CN.md#s3)。

### fail

`void fail(string message)`。以错误结束程序。

### platform, hasWindow

`string platform()` 返回 `"windows"`、`"linux"` 或 `"macos"`。`int hasWindow()` 在有窗口时返回 1。

### fileStem, joinPath, makeDirectory

`string fileStem(string path)` 返回不含扩展名的文件名。`string joinPath(string folder, string file)` 拼接路径。`void makeDirectory(string path)` 建立文件夹和它的上级。

### readText, writeText, appendText

`string readText(string path)`、`void writeText(string path, string text)`、`void appendText(string path, string text)`。读写 UTF-8 文本文件。

### loadFloats, floatCount, readFloats, writeFloats, appendFloats, replaceFloats

`Array<float> loadFloats(string path, int limit)`。读取整个文件。文件为空或超过 `limit` 个数时程序报错结束。

`int floatCount(string path)` 返回文件里的数值个数。

`void readFloats(string path, out Array<float> a)` 从文件读满数组，要求文件中的数值个数与数组长度相同。

`void writeFloats(string path, in Array<float> a)` 把数组写到文件里。`void appendFloats(string path, in Array<float> a)` 把数组追加到文件末尾。

`void replaceFloats(string path, in Array<float> a)` 将数组写入同一目录下的新文件，成功关闭后以原子方式将其重命名为 `path`。调用失败时，`path` 处已有的文件保持不变。替换只影响 `path` 对应的目录项（若为符号链接，替换链接本身），其他硬链接仍指向旧文件，新文件的权限可能与旧文件不同。

文件是小端 32 位浮点数，没有文件头。读写时遇到 NaN 或无穷大都报错。

<a id="image"></a>
## image.vg

只用于 CPU 代码。`readImage` 和 `writePng` 需要 Vulkan，其余函数在两个目标上都能使用。

### readImage, writePng

`Image<vec4> readImage(string path)`、`void writePng(string path, Image<vec4> a)`。读写 PNG。文件保存 sRGB 颜色，图像保存线性颜色，两者自动转换。写出时超出 0 至 1 的部分截断。

### previewPath

`void previewPath(string path)` 指定独立程序离屏运行时保存最后一张呈现图的 PNG 文件。启动器在程序成功结束时写出图像。传入空路径会恢复默认值，即工作目录中的 `preview.png`。有 `main` 的程序没有呈现图像时，启动器不写文件，也不删除旧图。若指定了非空路径，启动器会在标准错误中说明未写入该文件。[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)等程序通过调用此函数实现 `--preview` 选项。

### pngSize, readPng, storePng

`void pngSize(string path, out Array<int> shape)` 把宽和高依次写入长度为 2 的数组。

`void readPng(string path, int w, int h, out Array<int> rgba)` 按红、绿、蓝、透明度的顺序为每个像素读出四个 0 至 255 的整数。

`void storePng(string path, int w, int h, in Array<int> rgba)` 按同样的顺序写出像素。每个数只取低 8 位，需要先限制到 0 至 255。

### writePgm

`void writePgm(string path, int w, int h, in Array<int> pixels)`。写出 16 位灰度图。

<a id="input"></a>
## input.vg

输入在 `nextFrame()` 时采集一次，一帧之内不变。没有窗口或窗口没有焦点时，按键和按钮都为 0，指针坐标为 −1。

### keyDown

`int keyDown(int code)`。按键按下时返回 1。两次采集之间按下又松开的键也算按下一次。`code` 是 Windows 虚拟键码，Linux 和 macOS 沿用相同的编号。方向键左、上、右、下为 37 至 40，空格为 32，字母为大写字母的 ASCII 码。

### mouseDown

`int mouseDown(int button)`。鼠标按钮，1 为左键，2 为右键。

### mouseX, mouseY

`int mouseX()`、`int mouseY()`。指针在最近一次显示的图像中的像素坐标，图像以外为 −1。

### windowWidth, windowHeight

`int windowWidth()` 和 `int windowHeight()` 返回本帧开始时窗口内容区的宽高，单位为像素。没有窗口时默认返回 1440 和 1080。若由启动器处理 `--size WxH`，它会设置窗口初始大小或改写上述离屏默认值。程序自行读取参数时，`--size` 是普通输入，不会自动改变这两个函数的返回值。图像仍保留创建时指定的尺寸。
