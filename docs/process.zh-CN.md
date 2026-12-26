# 编译过程

[English](process.md)

这一页用四个程序说明编译器怎样安排存储、派发、绘制和等待。每个程序有两个版本，只差几行。对比两个版本，可以看到哪些改动会带来额外的开销。

本页用到三个词：

- 派发：交给显卡的一批计算。
- 渲染通道：画到同一组图像的若干次绘制。
- 屏障：让后面的工作等待前面的写入完成。

在[网页版](https://kaiyao-ge.github.io/vg-api/zh-CN/md_docs_2process.html)中可以切换两个版本，查看编译器列出的每一步。也可以用命令查看：

```powershell
.\vg build examples/compute/pressure.vg --dump-plan
```

输出中以 `vg` 开头的名称由编译器生成。例如 `vgNext_p` 存放数组 `p` 的新值，`vg_dw` 是源码中的局部变量 `dw`，`vgFault` 记录运行时检查发现的错误。

表中的数字来自程序结束时打印的统计，各项的含义见[性能与存储](performance.zh-CN.md#测量)。测量日期是 2026 年 12 月 26 日，使用 RTX 5070。

## 流体的压力迭代

不可压缩流体的求解器反复更新压力：每个格子把四个邻居之和减去源项，再乘 0.25。所有格子都要读邻居更新之前的值，因此通常要写两个数组，每轮交换一次。在 VG 的并行循环中，一次迭代能读到自己刚写入的内容，看不到其他迭代在本轮的写入。这里读取的邻居由其他迭代更新，所以读到的都是本轮开始时的值，[程序](../examples/compute/pressure.vg)只需要一个 `p`。

第二个版本中，每个格子只读取自己的旧值。两个版本的公式不同，算出的压力也不同，这里只比较它们占用的存储。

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

[程序](../examples/graphics/lanterns.vg)先在显卡上筛选可见的灯笼，算出每盏灯笼的亮度权重并求和。然后按筛选结果绘制实例，合成画面时用权重之和调节曝光。筛选留下多少个由数据决定，显卡直接用这个数作为绘制的实例数，不必先传回 CPU。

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

程序中写了 `chosen`、`lamps` 和 `weights` 三个数组。在第一个版本里，`chosen` 和 `weights` 只是中间结果，不占存储：`light` 并入筛选的最后一次派发，`emissionWeight` 并入求和。第二个版本里 CPU 要读取 `chosen`，编译器就把它写进存储。`light` 不能再并入筛选，`lamps` 因此多一次派发。CPU 每帧读取之前也要多等待一次。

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

编译器把目标相同的相邻绘制放进同一个渲染通道。第二个版本在两次绘制之间用计算循环读取一行深度，例如供自动对焦使用。计算不能放在 Vulkan 的渲染通道里，所以通道在这里断开，之后重新开始。把这个循环移到三次绘制之后，渲染通道就恢复为 20 次。不过那时读到的是画完大厅之后的深度，只有需要完整场景的深度时才适合这样改。

中途读取深度还会改变画面。下图是第 10 帧的同一处，放大四倍，左边连续绘制，右边中途读取深度：

<img src="../assets/room-edges.png" width="720">

原因在于 `smooth(picture)`，它让每个像素有四个样本，用来平滑物体的边缘。连续绘制时，三次绘制共用这四个样本。通道断开时，每个像素只留下一个颜色和一个深度：颜色取四个样本的平均值，深度取第一个样本。之后继续绘制，四个样本都从这组颜色和深度开始，原来的差别已经丢失。在物体边缘的像素里，物体没有盖住的样本还是清除时的天空色。颜色一旦平均，后画的大厅就补不上这一部分，边缘因此留下一圈浅蓝色。在 921,600 个像素中，两个版本有 10,313 个颜色不同。去掉 `smooth` 后，两个版本的画面完全相同。

## 梯度下降

[程序](../examples/compute/descent.vg)用十万个点拟合一条直线。每一步先求出两个梯度和损失（误差的平方和），再更新 `w` 和 `b`，所以打印的损失是这一步更新之前的。`w` 和 `b` 只由 GPU 函数读写。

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
-    print(loss);
```

| 100 步 | 最后打印损失 | 每步打印损失 |
|---|---:|---:|
| 派发 | 800 | 800 |
| 屏障 | 612 | 612 |
| 提交 | 26 | 100 |
| CPU 等待显卡 | 22 至 25 | 100 |

两个版本的计算相同。每步打印时，CPU 拿到这一步的损失之后才提交下一步，提交和等待都因此增加。改成隔若干步打印一次，等待会相应减少。

第一个版本也有等待。运行时每积累 32 次派发提交一次，队列最多保留 64 次未完成的派发。队列满时，CPU 要等前面的派发完成。最后打印损失时，也要等结果就绪。等待次数和运行速度有关，每次略有出入。

三个求和读取同一组样本，本可以在一次遍历中完成。编译器目前不会合并它们，每个求和各用两次派发。
