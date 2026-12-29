# 编译过程

[English](process.md)

改动一行代码，可能多一次派发，拆开一个渲染通道，或让 CPU 等待显卡。前四个例子改动源码，最后一个保留[《潮汐遗迹》](../examples/graphics/tide/README.zh-CN.md)的源码，只改编译设置。

在[网页版](https://kaiyao-ge.github.io/vg-api/zh-CN/md_docs_2process.html)中可以切换两个版本。把鼠标移到某一步上，或按 Tab 键选中它，就能看到对应的源码行。展开代码下方的 JSON，可以查看这段代码在 [Vulkan 计划](cli.zh-CN.md#explain)中对应的批次。在解压得到的 `vg` 文件夹或仓库根目录运行下面的命令可以查看完整计划。

```powershell
.\vg check examples/compute/pressure.vg --target vulkan --plan
```

一次**派发**让显卡执行一批计算。一个**渲染通道**把画到同一组图像的绘制放在一起。**屏障**让后续操作能看到前面的写入。JSON 中的 `vgNext_p` 存放数组 `p` 的新值，`vg_dw` 对应局部变量 `dw`，`vgFault` 记录运行时检查发现的错误。

计划列出可能执行的工作，表中给出[运行统计](performance.zh-CN.md#测量)。前四个例子在 Windows 上用版本 `7ffbf74` 和 RTX 5070 测量，目标为 Vulkan，存储采用默认设置。图形程序使用 `--headless --frames 10 --device RTX`。如果显卡已经完成工作，`host_waits` 统计的等待调用也可能立即返回。

## 流体的压力迭代

[求解器](../examples/compute/pressure.vg)每轮更新压力时，每个格子把四个邻居的压力相加，减去源项，再乘 0.25。所有格子都要读邻居在本轮开始时的压力。在 VG 的并行循环中，一次迭代能读到自己刚写入的内容，其他迭代的写入要等循环结束后才可见。因此源码中只需要一个 `p`。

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
| 数组存储峰值（`peak_pool_bytes`） | 12 MiB + 64 B | 8 MiB + 64 B |

两个版本的计划都为 `relax` 列出两个批次。如果 `source` 的两个维度都足够长，就能选用省去下标检查的第二个批次。每轮只执行其中一个。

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
| CPU 调用等待的次数 | 11 | 21 |

第一份计划中，筛选的四次派发直接生成 `lamps`。最后一次派发顺带执行 `light`，省去了 `chosen` 的存储。两个版本都把 `emissionWeight` 并入求和的第一次派发，省去 `weights` 的存储。

打印第一盏灯笼的大小时，CPU 要读取筛选结果。这时筛选要写出 `chosen`，再由单独的 `map` 生成 `lamps`，因此每帧多一次派发。打印前 CPU 还要等筛选结果就绪。

## 大厅的绘制

[程序](../examples/graphics/room/main.vg)每帧先从太阳的方向画出阴影图，再画出画面。每遍都有圆环、球和大厅三次绘制。切换渲染通道有开销，在分块渲染的显卡上尤其明显，因此画到同一组图像的绘制最好放在一起。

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
| 屏障 | 60 | 110 |

编译器把目标相同的相邻绘制放进同一个渲染通道。第二个版本在两次绘制之间用计算循环读取一行深度，例如供自动对焦使用。计算不能放在 Vulkan 的渲染通道里，所以通道在这里断开，之后重新开始。把这个循环移到三次绘制之后，渲染通道就恢复为 20 次。不过那时读到的是画完大厅之后的深度，只有需要完整场景的深度时才适合这样改。

中途读取深度还会改变画面。下图是第 10 帧的同一处，放大四倍，左边连续绘制，右边中途读取深度。

<img src="../assets/room-edges.png" width="720" alt="中途读取深度会拆开渲染通道，使物体边缘出现浅蓝色细线">

原因在于 `smooth(picture)`，它让每个像素有四个样本，用来平滑物体的边缘。连续绘制时，三次绘制共用这四个样本。通道断开时，每个像素只留下一个颜色和一个深度。颜色取四个样本的平均值，深度取第一个样本。之后继续绘制，四个样本都从这组颜色和深度开始，原来的差别已经丢失。在物体边缘的像素里，物体没有盖住的样本还是清除时的天空色。颜色一旦平均，后画的大厅就补不上这一部分，边缘因此留下一圈浅蓝色。在 921,600 个像素中，两个版本有 10,313 个颜色不同。去掉 `smooth` 后，两个版本的画面完全相同。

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
| CPU 调用等待的次数 | 两次运行分别为 23、25 | 100 |

两个版本的计算相同。每步打印时，CPU 拿到这一步的损失之后才提交下一步，提交和等待都因此增加。改成隔若干步打印一次，等待会相应减少。

运行时每积累 32 个任务就提交一次。如果 CPU 提前需要结果，运行时会提前提交。队列最多保留 64 个未完成的任务，其中也包括数据传输。即使在第一个版本中，如果队列里的位置还在使用，CPU 也要等待。等待次数会随运行速度而变化。

两个版本的 `learn` 计划相同。编译器保留三个独立的求和，每个各用两次派发。加上两次标量更新，每步共派发八次。

## 复用潮汐遗迹的面表

[faces.vg](../examples/graphics/tide/faces.vg) 先标记每个方块的外露面，再按原顺序筛选出这些面。即使只有镜头在移动，[主循环](../examples/graphics/tide/main.vg)也每帧调用 `extract()`。显卡每次要做多少工作？

```cpp
gpu void extract() {
    parallel for (int i : range(candidates.length())) {
        int cell = i/6;
        candidates[i] = exposed(cell%128,cell/128%64,cell/8192,i%6) ? i : -1;
    }
    surfaceIds = filter(candidates,validFace);
}
```

| `--bench 2`，320×180，121 帧 | `VG_REUSE=auto` | `VG_REUSE=off` |
|---|---:|---:|
| `extract` 的计划批次 | 9 | 9 |
| 程序派发总数 | 2740 | 3802 |
| 绘制次数 | 850 | 850 |
| 渲染通道数 | 850 | 850 |

对 `examples/graphics/tide/main.vg` 运行 `vg check` 时加上 `--plan`，找到 `function` 为 `extract` 的批次。默认设置下，这些批次的 [`reuse` 字段](performance.zh-CN.md#再次调用时复用结果)可以解释首次建表之后的三种情况。

- 只移动镜头时，CPU 可以省去全部九次派发。
- 点击落空时，显卡可以把工作量设为零，无需先把结果传回 CPU。这样的间接派发仍可能计入 `dispatches`。这次实验没有点空。
- `commit` 改动方块时，`conditional region` 允许第一个循环只重算受影响的邻域。改动一个方块就可能使后面所有面的位置发生变化，因此后续八个标为 `conditional full` 的批次仍要筛选整张候选表。

只有三帧需要更新面表。第 0 帧首次建表，第 60 帧拆除方块，第 120 帧撤销。其余 118 帧中，CPU 每帧都能省去 `extract` 的九次派发，合计正好是两组相差的 `(121 - 3) × 9 = 1062` 次。仅凭派发次数无法推算 GPU 实际执行了多少次着色器，也无法推算耗时。交换运行顺序再测一次，派发次数和末帧图像都没变，两版总耗时的快慢却对调了。这两轮测量无法说明整段程序能稳定提速。

这次测量使用版本 `7ffbf74`，在 Windows 上用 RTX 5070 运行 Vulkan 目标，采用默认存储策略。两份末帧 PNG 逐字节相同，其他帧没有比对。用自己的编译器复测时，执行以下命令，分别按两种设置重新编译运行，再比较两个文件的哈希。

```powershell
& {
    $reuse = $env:VG_REUSE
    $profileSetting = $env:VG_PROFILE
    try {
        $env:VG_PROFILE = '1'
        foreach ($mode in 'auto','off') {
            $env:VG_REUSE = $mode
            .\vg run examples/graphics/tide/main.vg --out "build/tide-$mode" -- `
                --headless --size 320x180 --bench 2 --frames 121 --preview "build/tide-$mode.png"
            if ($LASTEXITCODE) { throw "VG_REUSE=$mode failed" }
        }
        Get-FileHash build/tide-auto.png,build/tide-off.png
    } finally {
        $env:VG_REUSE = $reuse
        $env:VG_PROFILE = $profileSetting
    }
}
```
