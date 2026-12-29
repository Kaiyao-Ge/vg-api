# 二维流体

[English](README.md)

本例移植了 Pavel Dobryakov 的 [WebGL Fluid Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/tree/a2d292931f19d9b3b9f564e23e6c32729d2121c3)，保留其 [MIT 许可](./LICENSE)，并加入图片障碍物、可调黏性、输入回放和状态恢复。应用逻辑和数值计算都用 VG 编写。

[viewer.vg](viewer.vg) 打开窗口，也可以离屏绘制，需要 Vulkan。[main.vg](main.vg) 只计算和存档，可选 `vulkan` 或 `native`。下列命令在下载的 `vg` 文件夹或仓库根目录中执行。

## 运行与回放

打开窗口，加载障碍图并录制笔触。下列命令使用 PowerShell。省略 `--device RTX` 可使用默认 Vulkan 设备，也可以把 `RTX` 换成设备名称的一部分。

```powershell
.\vg build examples/simulation/fluid/viewer.vg --out dist/vulkan/fluid-viewer
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --mask assets/coffee.png --record brush.bin --save end.bin
```

按住左键拖动注入染料与动量。按住 ↑ 或 ↓ 可改变黏性，按 Esc 结束并写出指定存档。默认每 54 步循环一组演示笔触。同一步里手动笔触优先，`--quiet` 可关闭演示。查看器始终以 1440×1080 渲染，模拟网格可使用不同分辨率。网格第 0 行在底部，所以读图和读取鼠标时都要翻转纵坐标。

```powershell
# 以同一张障碍图从第 0 步开始离屏回放。
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --headless --mask assets/coffee.png --replay brush.bin --preview replay.png --save replay.bin

# 从终点继续计算 60 步。初始场、障碍和参数来自存档。
.\vg run examples/simulation/fluid/main.vg --target vulkan --out dist/vulkan/fluid-main -- --device RTX --load end.bin --frames 60 --save more.bin

# 在 CPU 上运行小规模计算。
.\vg run examples/simulation/fluid/main.vg --target native --out dist/native/fluid-main -- --size 24 --dye 48 --frames 4 --save cpu.bin
```

| 选项 | 含义 |
|---|---|
| `--size H`、`--dye D` | 速度网格和染料网格的高度，默认 96 和 384。上限 512 和 1024，下限 2。宽度取高度的 4/3 四舍五入 |
| `--frames N` | 本次前进的步数，模拟步长固定为 1/60 秒。默认离屏 120 步，窗口运行到关闭，回放运行到记录末尾 |
| `--mask path.png` | 障碍图，PNG 文件，按最近邻缩放到网格。RGB 均值乘以归一化透明度后达到 160 的位置为固体。每边最多 4096 像素，总计至多 4,194,240 像素 |
| `--viscosity K` | 每步显式扩散系数为 K/100，K 是 0 到 24 的整数。默认 0 |
| `--record path`、`--replay path` | 记录或读取每步实际笔触和黏性，二者互斥。回放忽略实时输入 |
| `--save path`、`--load path` | 退出时保存或启动时加载。加载时不能再指定尺寸、障碍图或黏性 |
| `--preview path.png` | `viewer.vg` 离屏运行时最后一帧的文件名，默认 `fluid.png` |

录制只保存事件，回放时须提供相同的初始条件，包括障碍图。要继续一段中断的回放，请同时传入存档和原录制文件。存档中的下一步步号减去录制起始步号，就是下一条事件的行号。例如，录制从第 40 步开始，存档的下一步是第 60 步，就从录制文件的第 20 行继续，行号从零算起。

每次录制至多 100 万步，绝对步号上限 1000 万。请为每个输出文件使用不同的路径。保存时先写文件头，再追加各个场，中途打断可能留下不完整的存档。分发时保留可执行文件旁的资源、运行库和许可。

## 算法及数据

[求解器](solver.vg) 保留上游[计算顺序](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/blob/a2d292931f19d9b3b9f564e23e6c32729d2121c3/script.js#L1231-L1294)。笔触同时改变速度和染料，影响从中心向外按高斯函数衰减。计算旋度、涡量约束和散度，将上轮压力乘 0.8，再做 20 轮 Jacobi 迭代。减去压力梯度后，先平流速度，再用新速度输运染料。

双线性插值使用单元中心，反向采样的位置超出网格时，取边界上的值。平流时速度每步除以 1+0.2/60，染料每步乘以 60/61，因此停止输入后，流动会渐渐变慢，颜色会渐渐变淡。

[有障碍的计算](boundary.vg) 在相邻格是固体时改用本格的值：求压力时用本格的压力代替邻格的压力，求散度时把垂直于边界的速度取反。回溯途中按小步检测障碍，首次遇到固体就停下。速度和染料的采样位置各存一个数组，跨步保留。这种方法按网格检测障碍，不与障碍的真实轮廓求交，也不严格保证质量守恒。[显示](viewer.vg) 根据染料梯度做局部光照。原版的 GUI、辉光和光束后处理没有移植。

[文件格式](state.vg) 使用小端 binary32。存档前 8 项为 `1401, 1, w, h, dw, dh, nextStep, settings`。设置值为黏性参数，关闭演示时再加 32。随后每个速度单元四项 `vx, vy, pressure, solid`，每个染料单元三项 `r, g, b`。事件文件每步九项 `step, viscosity, x, y, dx, dy, r, g, b`。位置归一化，x 为 −1 表示无笔触。读取时检查尺寸、长度、步号、数值范围，并拒绝 NaN 和无穷大。

## 自动管理场的版本

[求解器](solver.vg) 中速度、压力和染料各只有一份变量。每轮 Jacobi 用 `relax(grid,rhs,&p)` 更新压力，每格读取本轮开始时四个邻居的压力，下一轮读到新值。速度平流结束后，染料平流读到的就是新速度。障碍、黏性、显示和存档也使用这些变量。

运行 `.\vg build examples/simulation/fluid/main.vg --target vulkan --dump-plan` 可查看源码位置和存储决定。在 `relax`、`diffuse`、`advect` 的两个循环、`moveFlow`、`moveInk` 中查找 `overwrite` 标记。这六处更新都从旧版本读取邻格，直接写满另一份存储中的新版本，省去复制。实际运行时，没有障碍就调用 `advect`，有障碍就调用 `moveFlow` 和 `moveInk`。有障碍时，即使黏性为零，也要调用 `diffuse` 清除墙内速度。详见[性能与存储](../../../docs/performance.zh-CN.md#编译器的优化)。

## 复核

以下可选测试需要[源码仓库](../../../docs/contributing.zh-CN.md#运行测试)中的 `tests/`。请先编译支持 Vulkan 的 VG，再从仓库根目录运行命令。把 `RTX` 换成你的设备名称中的一部分。

```powershell
$env:VG_TEST_VULKAN = 'RTX'
python -m tests test_fluid
```

[测试](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/test_fluid.py) 用另外编写的 Python 双精度求解器核对 `native` 和指定的 Vulkan 设备。速度和压力网格为 32 × 24，染料为 64 × 48。逐步核对前四步的全部场值，最大绝对误差要求小于 0.001，相对 L2 误差小于 0.0001。还验证黏性、障碍、记录、中断恢复、损坏输入和尺寸预算。

若要对照上游，准备指定版本的 `script.js` 和支持 WebGL 2 的 Chromium 浏览器。下面的可选测试在独立临时配置中加载本地页面，校验源码指纹，固定输入和步长，跳过随机初始化、GUI 和可选后处理。

```powershell
git clone https://github.com/PavelDoGreat/WebGL-Fluid-Simulation.git build/webgl-fluid
git -C build/webgl-fluid checkout --detach a2d292931f19d9b3b9f564e23e6c32729d2121c3
.\vg build examples/simulation/fluid/main.vg --out dist/vulkan/fluid-main
python -B -m tests.compare_fluid build/webgl-fluid "C:\Program Files\Google\Chrome\Application\chrome.exe" dist/vulkan/fluid-main/main.exe
```

[对照程序](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/compare_fluid.py) 每步报告最大绝对误差和相对 L2 误差。WebGL 使用半精度纹理和硬件过滤，VG 使用 32 位浮点数组和显式插值，两者的结果有微小差异。
