# 编译过程

这一页用四个程序说明编译器怎样安排存储、派发、绘制和等待。每个程序有两个版本，只差几行。对比两个版本，可以看到哪些改动会带来额外的开销。

本页用到三个词：

- 派发：交给显卡的一批计算。
- 渲染通道：画到同一组图像的若干次绘制。
- 屏障：让后面的工作等待前面的写入完成。

在[网页版](https://kaiyao-ge.github.io/vg-api/md_docs_2process.html)中可以切换两个版本，查看编译器列出的每一步。也可以用命令查看：

```powershell
.\vg build examples/compute/pressure.vg --dump-plan
```

表中的数字来自程序结束时打印的统计，各项的含义见[性能与存储](performance.md#测量)。测量日期是 2026 年 12 月 26 日，使用 RTX 5070。

## 流体的压力迭代

不可压缩流体的求解器反复更新压力：每个格子把四个邻居之和减去源项，再乘 0.25。所有格子都要读邻居更新之前的值，因此通常要写两个数组，每轮交换一次。VG 的循环规定每次迭代读到循环开始时的值，所以[程序](../examples/compute/pressure.vg)只写一个 `p`。第二个版本中，每个格子只读取自己的旧值，用来对比存储。

```diff
 gpu void relax(Array<float,2> source, Array<float,2>& p) {
     parallel for (int y, int x : range(p.length(0), p.length(1))) {
-        float left  = x > 0 ? p[y,x-1] : 0;
-        float right = x+1 < p.length(1) ? p[y,x+1] : 0;
-        float up    = y > 0 ? p[y-1,x] : 0;
-        float down  = y+1 < p.length(0) ? p[y+1,x] : 0;
-        p[y,x] = 0.25*(left + right + up + down - source[y,x]);
+        p[y,x] = 0.8*p[y,x] - source[y,x];
     }
 }
@@
     for (int i = 0; i < 20; ++i) relax(source, &p);
```

| 1024 × 1024 个格子，20 轮 | 读取邻居 | 只读取自己的旧值 |
|---|---:|---:|
| 派发 | 20 | 20 |
| 数组占用的显存峰值 | 12 MiB | 8 MiB |

读取邻居时，编译器为 `p` 的新值另开一份存储，写满之后代替旧的一份。每个格子只读取自己的旧值时，读完就可以覆盖，因此原地修改。完整的[流体求解器](../examples/simulation/fluid/solver.vg)中，压力迭代属于前一种，迭代前把压力乘以 0.8 属于后一种。

## 筛选可见的灯笼

[程序](../examples/graphics/lanterns.vg)在显卡上筛选可见的灯笼，把结果用于实例绘制，再求出总亮度来决定曝光。筛选留下多少个由数据决定，显卡直接用这个数作为绘制的实例数。

```diff
 gpu void rise(float time) {
     parallel for (int i : range(seeds.length())) {
         float k = float(i);
         float size = 0.022 + 0.16 * exp(-0.079 * k);
         float x = 2.4 * fract(k * 0.618 + 0.31) - 1.2;
         float y = 0.61 - 2.1 * fract(k * 0.75488 + 0.049 * sin(7.0 * k) + 0.19 + time * (0.018 + size * 0.1));
         seeds[i] = {vec2(x + 0.04 * sin(k + time),y), size};
     }
     chosen = filter(seeds, visible);
     lamps = map(chosen, light);
     weights = map(lamps, emissionWeight);
     totalWeight = sum(weights);
 }
@@
 gpu void draw(Array<Lamp> lights, Image<vec4>& layer, Depth& z) {
     parallel for (auto f : instances(quad, lights, place, paper, target(layer, z))) {
@@
 gpu void compose(Image<vec4> lights, Image<vec4>& picture, Depth& z) {
     parallel for (auto f : rasterize(screen, project, target(picture,z))) {
@@
 cpu void main() {
     while (nextFrame()) {
         rise(seconds());
+        if (chosen.length() > 0) print(chosen[0].size);
         Image<vec4> layer = illuminate(lamps);
```

| 10 帧 | CPU 不读 `chosen` | CPU 读 `chosen` |
|---|---:|---:|
| 派发 | 70 | 80 |
| 屏障 | 80 | 90 |
| CPU 等待显卡 | 11 | 21 |

程序中写了 `chosen`、`lamps` 和 `weights` 三个数组。在第一个版本里，`chosen` 和 `weights` 只是中间结果，不占存储：`light` 并入筛选的最后一次派发，`emissionWeight` 并入求和。第二个版本里 CPU 要读取 `chosen`，编译器就把它写进存储，`lamps` 因此多一次派发，CPU 每帧也多等待一次。

## 大厅的绘制

[程序](../examples/graphics/room/main.vg)每帧画两遍：先从太阳的方向画出阴影图，再画出画面。每遍都有圆环、球和大厅三次绘制。切换渲染通道有开销，在分块渲染的显卡上尤其明显，因此画到同一组图像的绘制最好放在一起。

```diff
 Array<Lamp> lamps(96);
+Array<float> middle(1280);
@@
 gpu void cast(Mesh<Vertex> ring, Mesh<Vertex> ball, Mesh<Vertex> hall, Array<Thing> rings, Array<Thing> balls,
               Array<Thing> still, Depth& shadow) {
     parallel for (auto f : instances(front(ring), rings, fromSun, fromSun, target(shadow))) f.emit();
     parallel for (auto f : instances(front(ball), balls, fromSun, fromSun, target(shadow))) f.emit();
     parallel for (auto f : instances(front(hall), still, fromSun, fromSun, target(shadow))) f.emit();
 }
 gpu void draw(Mesh<Vertex> ring, Mesh<Vertex> ball, Mesh<Vertex> hall, Array<Thing> rings, Array<Thing> balls,
               Array<Thing> still, Depth shadow, Images<vec4> colors, Images<vec4> bumps,
               Image<vec4>& picture, Depth& z) {
     parallel for (auto f : instances(front(ring), rings, fromEye, placed, target(smooth(picture), z)))
         f.emit(shaded(f, shadow, colors, bumps));
     parallel for (auto f : instances(front(ball), balls, fromEye, placed, target(smooth(picture), z)))
         f.emit(shaded(f, shadow, colors, bumps));
+    parallel for (int x : range(middle.length())) middle[x] = z[360,x];
     parallel for (auto f : instances(front(hall), still, fromEye, placed, target(smooth(picture), z)))
         f.emit(shaded(f, shadow, colors, bumps));
 }
```

| 10 帧 | 连续绘制 | 中途读取深度 |
|---|---:|---:|
| 绘制 | 60 | 60 |
| 渲染通道 | 20 | 30 |
| 屏障 | 61 | 121 |

编译器把目标相同的相邻绘制放进同一个渲染通道。第二个版本在两次绘制之间用计算循环读取一行深度，例如供自动对焦使用。计算不能放在 Vulkan 的渲染通道里，所以通道在这里断开，之后重新开始。把这个循环移到三次绘制之后，渲染通道就恢复为 20 次。

## 梯度下降

[程序](../examples/compute/descent.vg)用十万个点拟合一条直线。每一步求出两个梯度和损失（误差的平方和），再更新 `w` 和 `b`。这两个数只由 GPU 函数读写。

```diff
 gpu void learn(Array<Sample> samples) {
     float dw = sum(map(samples, slope));
     float db = sum(map(samples, error));
     loss = sum(map(samples, square));
     w = w - dw/samples.length();
     b = b - db/samples.length();
 }
@@
     for (int i = 0; i < 100; ++i) {
         learn(samples);
+        print(loss);
     }
     print(loss);
```

| 100 步 | 最后打印损失 | 每步打印损失 |
|---|---:|---:|
| 派发 | 800 | 800 |
| 屏障 | 612 | 612 |
| 提交 | 26 | 100 |
| CPU 等待显卡 | 22 至 25 | 100 |

两个版本的计算相同。每步打印时，CPU 拿到这一步的损失之后才提交下一步，提交和等待都因此增加。改成隔若干步打印一次，等待会相应减少。

第一个版本的等待来自队列排满。运行时每 32 次派发提交一次，队列最多容纳 64 次派发，排满后 CPU 等待前面的派发完成。等待次数和运行速度有关，每次略有出入。

三个求和读取同一组样本，本可以在一次遍历中完成。编译器目前不会合并它们，每个求和各用两次派发。
