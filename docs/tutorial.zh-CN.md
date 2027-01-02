# 教程

[English](tutorial.md)

本教程从一个数组开始，最后在同一个程序里移动两万个点并把它们画出来。[安装 VG](install.zh-CN.md) 后，把每个完整示例依次保存为 `demo.vg`，放在解压得到的 `vg` 文件夹或仓库根目录中，在同一目录执行命令。Linux 和 macOS 上把 `.\vg` 换成 `./vg`。

前六节只用 CPU 就能运行。

```powershell
.\vg run demo.vg --target native
```

有支持 Vulkan 1.3 的设备时，所有示例都可以用默认目标运行。第七节起的图形示例需要 Vulkan。

```powershell
.\vg run demo.vg
```

下文的输出只列出 `print` 的结果。VG 还会根据运行目标打印不同的统计摘要。

## 1　第一个程序

```cpp
gpu void twice(Array<float>& a) {
    parallel for (int i : range(a.length())) a[i] = a[i] * 2;
}

cpu void main() {
    Array<float> a(1024);
    a[0] = 42;
    twice(&a);
    print(a[0]);
}
```

```text
84
```

- 程序从 `cpu void main()` 开始。它调用 `gpu void twice`，在所选目标上执行并行循环。
- `Array<float> a(1024);` 创建 1024 个零。CPU 和 GPU 使用同一个 `a`，上传、下载和等待由 VG 安排。
- `parallel for` 对每个 `i` 执行一次循环体，各次之间没有先后顺序。
- `Array<float>& a` 表示函数会修改 `a`。调用时也要写 `&a`，这样从调用处就能看出谁会被修改。

使用 Vulkan 时，`twice(&a)` 可能在 GPU 完成之前就返回。`print(a[0])` 需要这个值，运行时在这里等待。

## 2　数组是值

赋值得到一个独立的数组。之后修改其中一个，另一个不变。

```cpp
gpu void add(Array<int>& a, int k) {
    parallel for (int i : range(a.length())) a[i] += k;
}

cpu void main() {
    Array<int> a = {1, 2, 3};
    Array<int> before = a;
    add(&a, 10);
    print(a[0]);
    print(before[0]);
}
```

```text
11
1
```

`before = a` 本身不复制数据，两个名字先共用一份存储。等到其中一个要被修改，才分成两份。没有 `&` 的数组形参是只读的，写入它会在编译时报错 `E0103`。

## 3　读取邻居

一次迭代能看到自己写过的内容，看不到其他迭代写的内容。因此平滑可以直接写在同一个数组上，不必准备第二个数组。

```cpp
gpu void soften(Array<float>& a) {
    parallel for (int i : range(a.length()))
        if (i > 0 && i + 1 < a.length()) a[i] = (a[i-1] + a[i] + a[i+1]) / 3;
}

cpu void main() {
    Array<float> a = {0, 0, 9, 0, 0};
    soften(&a);
    for (int i = 0; i < a.length(); ++i) print(a[i]);
}
```

```text
0
3
3
3
0
```

这里每次读取得到的都是进入循环时的值。编译器发现迭代之间互相读写，就为这次循环保留旧内容。

两次迭代写同一个元素是错误，报告为 `E0203`。要把多个值加到同一个位置，用下一节的 `scatterAdd`。

## 4　整组运算

`map`、`filter`、`sum`、`scan` 等对整个数组操作，可以嵌套使用。

```cpp
struct Order { int customer; float price; };

gpu bool large(Order o, float limit) { return o.price >= limit; }
gpu float price(Order o) { return o.price; }
gpu float revenue(Array<Order> orders, float limit) {
    return sum(map(filter(orders, large, limit), price));
}

gpu int customer(Order o) { return o.customer; }
gpu void visits(Array<Order> orders, Array<int>& counts) {
    scatterAdd(map(orders, customer), 1, &counts);
}

cpu void main() {
    Array<Order> orders = { {1, 20}, {2, 5}, {1, 50}, {3, 8} };
    print(revenue(orders, 10));
    Array<int> counts(4);
    visits(orders, &counts);
    print(counts[1]);
}
```

```text
70
2
```

`large` 和 `price` 是普通函数，每次处理一个元素。写在函数名后面的 `limit` 是附加的参数。`filter` 的结果有多长，要到 GPU 算完才知道，后面的 `map` 和 `sum` 直接在 GPU 上使用这个长度。

## 5　二维数组

```cpp
gpu void spread(Array<float,2>& t) {
    parallel for (int y, int x : range(t.length(0), t.length(1))) {
        float around = 0;
        if (x > 0) around += t[y, x-1];
        if (y > 0) around += t[y-1, x];
        if (x + 1 < t.length(1)) around += t[y, x+1];
        if (y + 1 < t.length(0)) around += t[y+1, x];
        t[y, x] = 0.5 * t[y, x] + 0.125 * around;
    }
}

cpu void main() {
    Array<float,2> t(64, 64);
    t[32, 32] = 1024;
    for (int k = 0; k < 2; ++k) spread(&t);
    print(t[32, 32]);
    print(t[32, 33]);
}
```

```text
320
128
```

形状是数组的一部分，`t.length(0)` 是行数，`t.length(1)` 是列数。每一维分别检查越界。即使上一行存在，`t[y, -1]` 也会报错，不会读到上一行的末尾。

## 6　出错时看什么

把第 3 节的条件改成 `if (i > 0)`，最后一次迭代就会读到数组外面：

```text
VG E0201  GPU array index out of bounds (index 5, length 5)
  demo.vg:3:44 in soften()
            if (i > 0) a[i] = (a[i-1] + a[i] + a[i+1]) / 3;
                                               ^
  iteration 4
  called from demo.vg:8:5 in main()
```

错误里有下标、长度、源码位置、迭代号和调用位置。编译器能证明安全的访问省去检查。各个编号的含义见[错误与排查](errors.zh-CN.md)。

## 7　第一张图

从这里开始需要 Vulkan。

```cpp
gpu void paint(Image<vec4>& picture, float t) {
    parallel for (int y, int x : range(picture.length(0), picture.length(1))) {
        vec2 p = vec2(x, y) / picture.length(0);
        float wave = 0.5 + 0.5 * sin(20 * length(p - vec2(0.67, 0.5)) - 4 * t);
        picture[y, x] = vec4(vec3(0.1, 0.4, 0.9) * wave, 1);
    }
}

cpu void main() {
    Image<vec4> picture(480, 640);
    while (nextFrame()) {
        paint(&picture, seconds());
        present(picture);
    }
}
```

`Image<vec4>` 的用法与二维数组相同，每个像素是一个 `vec4`。`nextFrame()` 开始新的一帧，关闭窗口后返回假。`present` 显示图像。也可以不打开窗口，把画面存成文件：

```powershell
.\vg run demo.vg -- --headless --frames 30
```

第 30 帧中，亮环所在的位置就是波峰。VG 把最后一次传给 `present` 的图像写入当前目录的 `preview.png`。如果删去 `present` 调用，这个离屏程序仍能正常结束，已有的预览图也会保留。

![第 30 帧中围绕画面中心的蓝色圆环](../assets/tutorial-waves.png)

## 8　绘制三角形

```cpp
struct Vertex { vec2 at; vec3 color; };
Mesh<Vertex> triangle = {
    { vec2( 0.0, -0.7), vec3(1.0, 0.3, 0.1) },
    { vec2( 0.7,  0.6), vec3(0.1, 0.8, 0.4) },
    { vec2(-0.7,  0.6), vec3(0.2, 0.3, 1.0) },
};

gpu vec4 place(Vertex v) { return vec4(v.at, 0, 1); }

gpu void draw(Image<vec4>& picture) {
    parallel for (auto f : rasterize(triangle, place, target(picture)))
        f.emit(f.color);
}

cpu void main() {
    while (nextFrame()) {
        Image<vec4> picture(720, 960);
        clear(picture, vec4(0.02, 0.02, 0.05, 1));
        draw(&picture);
        present(picture);
    }
}
```

- `Mesh<Vertex>` 每三个顶点组成一个三角形，顶点是普通结构体。
- `place` 对每个顶点计算屏幕上的位置。`x` 从 −1 到 1 对应从左到右，`y` 从 −1 到 1 对应从上到下。
- `rasterize` 得到三角形覆盖的像素，循环对每个像素执行一次。`f.color` 是三个顶点的颜色在这个像素处的插值。
- `f.emit` 写入像素。新图像的四个分量都是 0，`clear` 先把它填成不透明的深色。

绘制也是一个 `parallel for`，着色器、绑定和管线由 VG 生成。三角形静止不动，保存一帧就能看到三种颜色怎样过渡。

```powershell
.\vg run demo.vg -- --headless --frames 1
```

![三角形的顶角是橙色，左下角是蓝色，右下角是绿色](../assets/tutorial-triangle.png)

## 9　计算和绘制用同一份数据

```cpp
struct Corner { vec2 at; };
struct Dot { vec2 at; vec2 speed; };

Mesh<Corner> square = {
    {vec2(-1,-1)}, {vec2(1,-1)}, {vec2(1,1)},
    {vec2(-1,-1)}, {vec2(1,1)}, {vec2(-1,1)}
};

gpu float random(int i) { return fract(sin(i * 12.9898) * 43758.5453); }

gpu void start(Array<Dot>& dots) {
    parallel for (int i : range(dots.length())) {
        float angle = 6.2832 * random(i);
        dots[i] = { vec2(0), (0.1 + random(i + 7)) * vec2(cos(angle), sin(angle)) };
    }
}

gpu void move(Array<Dot>& dots, float dt) {
    parallel for (int i : range(dots.length())) {
        Dot d = dots[i];
        d.at += d.speed * dt;
        if (abs(d.at.x) > 1) d.speed.x = -d.speed.x;
        if (abs(d.at.y) > 1) d.speed.y = -d.speed.y;
        dots[i] = d;
    }
}

gpu vec4 place(Corner c, Dot d) { return vec4(d.at + 0.005 * c.at, 0, 1); }
gpu Corner glow(Corner c, Dot d) { return c; }

gpu void draw(Array<Dot> dots, Image<vec4>& picture) {
    parallel for (auto f : instances(square, dots, place, glow, target(picture)))
        f.add(vec3(0.2, 0.5, 1.0) * max(1 - dot(f.at, f.at), 0));
}

cpu void main() {
    Array<Dot> dots(20000);
    start(&dots);
    while (nextFrame()) {
        move(&dots, deltaTime());
        Image<vec4> picture(800, 800);
        clear(picture, vec4(0, 0, 0, 1));
        draw(dots, &picture);
        present(picture);
    }
}
```

`move` 写入 `dots`，`draw` 读取它。VG 安排先更新再绘制，CPU 无需读回粒子数据。数组放在哪里由[存储策略](performance.zh-CN.md#数组的存储位置)决定。`instances` 为每个 `Dot` 画一次 `square`。`f.add` 把颜色加到已有的像素上。

用 `seconds()` 和 `deltaTime()` 取时间。用 `--headless` 离屏运行时，每帧固定前进 1/60 秒。试着把第 60 帧保存到 `preview.png`。

```powershell
.\vg run demo.vg -- --headless --frames 60
```

![第 60 帧中从中心散开的蓝色光点](../assets/tutorial-particles.png)

画面中心留了一块空白，因为最慢的光点速度也有 `0.1`。试着改用 `--frames 30`，看看中心的空白会缩小多少。

## 接下来

- [计算](compute.zh-CN.md)和[图形](graphics.zh-CN.md)按主题说明全部能力。
- 在[示例](../examples/README.zh-CN.md)里看看实例绘制的其他用途。例如[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)用一个实例画一个方块的外露面。
- [与 C 和 C++ 互相调用](interop.zh-CN.md)说明怎样把 VG 放进已有的工程。
- [性能与存储](performance.zh-CN.md)说明怎样测量，以及编译器做了哪些优化。
