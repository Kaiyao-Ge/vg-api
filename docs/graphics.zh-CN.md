# 图形

[English](graphics.md)

VG 的绘制也是 `parallel for`。顶点变换和像素计算是普通的 `gpu` 函数，图像和网格是普通的值，绑定、布局和资源状态由 VG 处理。图形需要 `vulkan` 目标。

## 帧

```cpp
while (nextFrame()) {
    draw(seconds(), &picture);
    present(picture);
}
```

`nextFrame()` 结束上一帧并开始新的一帧，窗口关闭或达到启动器指定的帧数上限时返回假。[自行解析参数](cli.zh-CN.md#程序的选项)的程序自己决定何时退出循环。`seconds()` 是从第一帧开始的时间，`deltaTime()` 是与上一帧的间隔，单位都是秒。离屏运行时每帧固定前进 1/60 秒。`present(image)` 每帧至多调用一次，图像可以是任意尺寸，显示时按比例缩放到窗口。

[input.vg](../lib/input.vg) 提供键盘、鼠标和窗口尺寸，见[库参考](library.zh-CN.md#input)。

## 图像

```cpp
Image<vec4> color(720, 1280);         // 高、宽，像素初始为 0
Image<vec4, unorm8> small(256, 256);  // 每个分量 8 位
Image<float, f32> height(512, 512);   // 每个像素一个 32 位浮点
Images<vec4> layers(4, 720, 1280);    // 四张同样大小的图像
Depth z(720, 1280);                   // 深度，初始为 1
```

像素类型为 `float`、`vec2` 或 `vec4`。存储格式默认为 16 位浮点，另有 `f32`、`unorm8` 和 `srgb8`。计算始终使用 32 位浮点。`srgb8` 只用于 `vec4`，可以绘制和赋值，不能在循环中写入。

| 写法 | 作用 | 位置 |
|---|---|---|
| `a[y,x]` | 读写一个像素 | GPU 循环。片元只能读 |
| `sample(a, uv)`、`tile(a, uv)` | 在像素之间插值。`uv` 从 0 到 1 覆盖整张图，`tile` 在图外重复 | 循环、顶点和片元 |
| `sample(a, uv, level)` | 指定 mipmap 级别。0 是原图，每加 1 边长减半 | 同上 |
| `cube(m, direction)` | 把六层当作立方体贴图采样 | 同上 |
| `a = mipmaps(a);` | 生成较小的级别 | CPU |
| `m[i]`、`a.level(k)` | 图像的一层、一个级别。可以像图像变量一样传递和赋值 | CPU |
| `clear(a, value);` | 把全部像素设为同一个值 | CPU |
| `readImage(path)`、`writePng(path, a)` | 读写 PNG，需要导入 [image.vg](../lib/image.vg) | CPU |

图像保存线性颜色，显示和写出 PNG 时转换为 sRGB。

下面的程序计算一张图，再把它的较小级别叠加回去，得到发光的效果：

```cpp
gpu void rings(Image<vec4>& a) {
    parallel for (int y, int x : range(a.length(0), a.length(1))) {
        float r = length(vec2(x, y) - vec2(320, 240));
        a[y,x] = vec4(vec3(1.0, 0.5, 0.2) * step(abs(mod(r, 80) - 40), 1.5), 1);
    }
}
gpu void glow(Image<vec4> sharp, Image<vec4>& result) {
    parallel for (int y, int x : range(result.length(0), result.length(1))) {
        vec2 uv = (vec2(x, y) + 0.5) / vec2(result.length(1), result.length(0));
        vec3 light = sharp[y,x].rgb;
        for (int k = 1; k < 6; ++k) light += sample(sharp, uv, k).rgb;
        result[y,x] = vec4(light, 1);
    }
}

cpu void main() {
    Image<vec4> sharp(480, 640);
    rings(&sharp);
    sharp = mipmaps(sharp);
    Image<vec4> picture(480, 640);
    glow(sharp, &picture);
    while (nextFrame()) present(picture);
}
```

## 网格

```cpp
struct Vertex { vec3 position; vec3 normal; };
Mesh<Vertex> triangle = { {vec3(0,1,0), vec3(0,0,1)}, {vec3(-1,-1,0), vec3(0,0,1)}, {vec3(1,-1,0), vec3(0,0,1)} };
Mesh<Vertex> model = load("model.bin");
```

顶点是普通结构体。没有索引时，每三个顶点组成一个三角形。CPU 代码可以用数组建立网格，写 `mesh(vertices)` 或 `mesh(vertices, indices)`。数组可以由 GPU 循环算出。`load` 读取没有文件头的顶点数据，布局见[规范 11.1 节](spec.zh-CN.md#s11)。

`parallel for (auto v : mesh.vertices)` 逐个修改顶点。

## 绘制

```cpp
parallel for (auto f : rasterize(mesh, project, target(color, z))) f.emit(...);
```

- `project` 接收一个顶点，返回裁剪空间中的 `vec4`。
- `f` 是一个片元。`f.字段名` 是顶点字段的插值，`f.pixel` 是像素中心。
- 循环体的每条路径以一次输出或 `discard` 结束。

绘制到哪里、怎样比较深度、怎样混合，都写在这个循环里：

| 写法 | 作用 |
|---|---|
| `target(a, z)` | 写颜色，比较并写入深度 |
| `target(a, b, z)` | 同时写多张图像，`f.emit` 传入一个结构体，字段依次对应各张图像 |
| `target(a, in z)` | 只比较深度，不写入 |
| `target(a)`、`target(z)` | 不使用深度、只写深度 |
| `target(smooth(a), z)` | 每个像素四个样本，绘制结束时取平均 |
| `f.emit(value)` | 替换像素。只写深度时写 `f.emit()` |
| `f.over(color)` | 按预乘 alpha 覆盖在原像素上 |
| `f.add(rgb)` | 加到原像素上 |
| `front(mesh)`、`back(mesh)` | 只画正面、只画背面。正面的顶点在屏幕上按逆时针排列 |

完整的三维例子。`camera` 是全局变量，CPU 每帧更新它，顶点函数直接读取：

```cpp
struct Vertex { vec3 position; vec3 normal; };
mat4 camera;

gpu vec3 axis(int k) { return vec3(float(k == 0), float(k == 1), float(k == 2)); }
gpu void faces(Array<Vertex,2>& v) {
    parallel for (int f, int k : range(6, 6)) {
        vec3 n = (f % 2 == 0 ? 1.0 : -1.0) * axis(f / 2);
        vec3 a = axis((f / 2 + 1) % 3);
        vec3 b = cross(n, a);
        int c = k < 3 ? k : 6 - k;  // 0 1 2 3 2 1
        v[f,k] = { n + (c % 2 == 0 ? -1.0 : 1.0) * a + (c < 2 ? -1.0 : 1.0) * b, n };
    }
}

gpu vec4 project(Vertex v) { return camera * vec4(v.position, 1); }

gpu void draw(Mesh<Vertex> cube, Image<vec4>& color, Depth& z) {
    parallel for (auto f : rasterize(front(cube), project, target(smooth(color), z))) {
        float light = 0.2 + 0.8 * max(dot(f.normal, normalize(vec3(2, 3, 4))), 0);
        f.emit(vec3(0.9, 0.6, 0.3) * light);
    }
}

cpu void main() {
    Array<Vertex,2> corners(6, 6);
    faces(&corners);
    Mesh<Vertex> cube = mesh(flatten(corners));
    while (nextFrame()) {
        vec3 eye = rotateY(vec3(0, 3, 6), 40 * seconds());
        camera = perspective(eye, vec3(0), 0.8, 16.0 / 9, 0.1, 100);
        Image<vec4> color(720, 1280);
        Depth z(720, 1280);
        clear(color, vec4(0.05, 0.07, 0.1, 1));
        draw(cube, &color, &z);
        present(color);
    }
}
```

## 实例

`instances(mesh, items, project, payload, destination)` 为数组中的每一项画一次网格。`project(vertex, item)` 返回位置，`payload(vertex, item)` 返回传给片元的属性值，可以是结构体，也可以是一个数或向量。`items` 是一个数组。它可以是接收了 `filter` 结果的数组，这时直接按 GPU 上的长度绘制。教程第 9 节有[完整的程序](tutorial.zh-CN.md)。

需要把相机矩阵或其他数值传给 `project` 时，写成 `instances(mesh, items, project, payload, view, destination)`。

在[潮汐遗迹](../examples/graphics/tide/README.zh-CN.md)中，[faces.vg](../examples/graphics/tide/faces.vg) 从每个格子的六个候选面中筛出外露面，把编号存入 `surfaceIds`。[view.vg](../examples/graphics/tide/view.vg) 中的 `mainFaces` 为每个编号画一个四边形。只移动相机时，VG 可以[复用这份列表和它的长度](process.zh-CN.md#复用潮汐遗迹的面表)，再绘制新的视图。

`surfaces` 中另有一张存放面编号的图像 `tag`。因为后续没有读取，VG 可以在主视图和镜像视图中都[省去这个绘制附件](performance.zh-CN.md#之后不再读取的数组)，同时保留片元表达式中的检查。图像池另行管理存储，在图像用完后回收空间。

## 相机与阴影

- `perspective(eye, target, fovY, aspect, near, far)` 和 `ortho(eye, target, halfSize, near, far)` 返回观察与投影合成的矩阵。
- 从光源的位置画一张深度图，再用 `shadowTest(shadow, view, position, normal)` 得到受光比例，就能绘制阴影。[courtyard.vg](../examples/graphics/courtyard.vg) 是最短的例子。
- 点光源可以用 `cubeFace` 画六个面，级联阴影可以用 `copy` 把深度存入 `Images<float,f32>` 的各层。

## 常见算法的写法

| 算法 | 示例 |
|---|---|
| 阴影图、级联阴影、PCSS 软阴影 | [courtyard.vg](../examples/graphics/courtyard.vg)、[gbuffer.vg](../examples/graphics/gbuffer.vg)、[soft-shadows.vg](../examples/graphics/soft-shadows.vg) |
| 基于物理的材质、法线贴图、多重采样 | [room](../examples/graphics/room/main.vg) |
| 延迟渲染、环境光遮蔽、泛光 | [deferred](../examples/graphics/deferred/main.vg) |
| 屏幕空间反射，用最近表面的多级图像加速 | [reflections.vg](../examples/graphics/reflections.vg) |
| 体积雾 | [gbuffer.vg](../examples/graphics/gbuffer.vg) |
| 半透明排序混合、叠加混合、文字 | [sparks](../examples/graphics/sparks/main.vg) |
| 跨帧累积 | [flow](../examples/simulation/flow/main.vg)、[views.vg](../examples/graphics/views.vg) |
| 体素外露面、水面镜像反射 | [潮汐遗迹](../examples/graphics/tide/README.zh-CN.md) |

## 与 GPU 调试器一起使用

生成的 SPIR-V 带有 VG 的文件名和行号，可以在 RenderDoc 等工具中查看。`vg build` 加 `--dump-plan` 会列出各批次的摘要，标出每个批次第一个循环的源码位置。一个渲染通道可以合并多次绘制。要定位每次绘制，请查看 [`vg check 文件 --plan`](cli.zh-CN.md#explain) 输出中的 `loops[].site`。
