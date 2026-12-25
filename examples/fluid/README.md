# 二维流体

本例移植了 Pavel Dobryakov 的 [WebGL Fluid Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/tree/a2d292931f19d9b3b9f564e23e6c32729d2121c3)，保留 [MIT 许可](LICENSE)。[首版](first/) 保留第一次移植时的写法，可以单独运行。[扩展版](application.vg) 用现在的语言重写了同一个求解器，加入图片障碍物、可调黏性、输入回放和状态恢复。应用逻辑和数值计算都用 VG 编写。原生库处理 PNG、字节读写和系统输入。

在仓库根目录执行下列命令。依赖和其他平台说明见[项目首页](../../README.md)。窗口仅支持 Vulkan。除了窗口，Vulkan 还支持离屏绘制。计算入口 `main.vg` 可选 `vulkan`、`cpu-ref` 或 `native`。

## 运行及回放

先看首次移植的效果。三个位置参数依次为速度网格高度、染料网格高度和步数。下列命令会在当前目录写入 `first.png`。

```powershell
.\vg.cmd run examples/fluid/first/viewer.vg --out dist/vulkan/fluid-first-viewer -- --device RTX --headless 128 768 270
```

运行扩展版，打开窗口、加载障碍图并录制笔触。

```powershell
.\vg.cmd build examples/fluid/viewer.vg --out dist/vulkan/fluid-viewer
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --mask assets/coffee.png --record brush.bin --save end.bin
```

按住左键拖动注入染料与动量。按住 ↑ 或 ↓ 可改变黏性，按 Esc 结束并写出指定存档。默认每 54 步循环一组演示笔触，`--quiet` 只保留手动输入。屏幕与网格均为约 4∶3。网格行号从下向上，读图和读取鼠标时分别转换坐标。

```powershell
# 以同一张障碍图从第 0 步开始回放。无须再次打开窗口。
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --headless --mask assets/coffee.png --replay brush.bin --preview replay.png --save replay.bin

# 从终点继续计算 60 步。初始场、障碍和参数来自存档。
.\vg.cmd run examples/fluid/main.vg --target vulkan --out dist/vulkan/fluid-main -- --device RTX --load end.bin --frames 60 --save more.bin

# 在没有 GPU 的机器上运行小规模计算。
.\vg.cmd run examples/fluid/main.vg --target cpu-ref --out dist/cpu-ref/fluid-main -- --size 24 --dye 48 --frames 4 --save cpu.bin
```

| 选项 | 含义 |
|---|---|
| `--size H`、`--dye D` | 速度和染料的高度，默认 96 和 384。上限 512 和 1024，下限 2。宽度取高度的 4/3 四舍五入 |
| `--frames N` | 本次前进的步数，模拟步长固定为 1/60 秒。默认离屏 120 步，窗口运行到关闭，回放运行到记录末尾 |
| `--mask path.png` | PNG 最近邻缩放。RGB 均值乘归一化透明度达到 160 的位置为固体。每边最多 4096 像素，总计至多 4,194,240 像素 |
| `--viscosity K` | 每步显式扩散系数为 K/100，K 是 0 到 24 的整数。默认 0 |
| `--record path`、`--replay path` | 记录或读取每步实际笔触和黏性，二者互斥。回放忽略实时输入 |
| `--save path`、`--load path` | 退出时保存或启动时加载。加载时不同时指定尺寸、障碍图或黏性 |
| `--preview path.png` | 离屏窗口入口的末帧，默认写入 `fluid.png` |

录制只保存事件，重放时须提供相同的初始条件。可先回放若干步并保存，再以 `--load` 和原 `--replay` 从对应步号继续。每次录制至多 100 万步，绝对步号上限 1000 万。使用独立的输出路径，已有文件会被覆盖。分发时保留可执行文件旁的资源、运行库和许可。

## 算法及数据

[求解器](solver.vg) 保留上游[计算顺序](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/blob/a2d292931f19d9b3b9f564e23e6c32729d2121c3/script.js#L1231-L1294)。笔触同时给速度和染料增加高斯分布。计算旋度、涡量约束和散度，将上轮压力乘 0.8，再做 20 轮 Jacobi 迭代。减去压力梯度后，先平流速度，再用新速度输运染料。双线性插值使用单元中心，反向采样在网格边界夹取。VG 安排绑定、传输和等待。

[有障碍的计算](boundary.vg) 把固体邻居指向当前单元。边界的压力取本格值，求散度时镜像法向速度。回溯途中按小步检测障碍，首次遇到固体就停下。速度和染料的采样位置各存一个数组，跨步保留。这个方法适合演示，缺少连续几何求交和严格的质量守恒保证。[显示](viewer.vg) 根据染料梯度做局部光照，未移植原版的 GUI、辉光和光束后处理。

[文件格式](state.vg) 使用小端 binary32。存档前 8 项为 `1401, 1, w, h, dw, dh, nextStep, settings`。设置值为黏性参数，关闭演示时再加 32。随后每个速度单元四项 `vx, vy, pressure, solid`，每个染料单元三项 `r, g, b`。事件文件每步九项 `step, viscosity, x, y, dx, dy, r, g, b`。位置归一化，x 为 −1 表示无笔触。检查尺寸、长度、步号、数值范围和有限性，格式没有校验和。

## 自动管理场的版本

[当前求解器](solver.vg) 只声明一份速度、压力和染料。每轮 Jacobi 用 `relax(grid,rhs,&p)` 更新压力。每格读取本轮开始时的四邻压力，下一轮自动读新值。速度平流结束后，染料平流立即读到新速度。障碍、黏性、显示和存档使用相同的变量，无须根据步数选缓冲。首版保留手动交换，供回归对照。

运行 `.\vg.cmd build examples/fluid/main.vg --target vulkan --dump-plan` 可查看每个内核的源码位置和缓冲决策。六处邻域更新均标为 `overwrite`，直接写满下一版本，无须复制旧数据。`preserve` 表示需要保留旧内容，`check writers` 表示运行时检查重复写入。后两种情况在本例中都没有出现。

### 改用现在的语言

第一次移植时还没有二维数组和含数组的记录。扩展版现在的写法如下，算法和存档格式不变。

| 原来 | 现在 |
|---|---|
| 一维数组，宽度另传，用 `i/w*w` 换算行列 | `Array<Flow,2> u(h,w)`，读写 `u[y,x]`，尺寸取自 `u.length(0)` |
| 每次插值列出四个取样点 | `flowAt(u,s)`、`inkAt(dye,s)`，由 `gpu auto` 展开 |
| 各个场逐一传给 `solve` 和 `displayFluid` | 一个记录 `Fluid`，写作 `solve(&f,nu)`、`displayFluid(f)` |
| 存档按偏移逐项写入 | 文件头写成列表，两组场各用一个三维数组 |
| 无障碍和有障碍各有一段求邻居的代码 | 只有 `topology` |

连同当时与首版共用的部分，非空非注释行从 570 减到 472。默认、黏性、障碍、录制、回放和续算的存档，在 RTX 5070 和原生 CPU 上都与改写前逐字节相同，离屏画面在 RTX 5070 和 AMD 核显上也相同。

下表为 RTX 5070 上每步微秒数，关闭验证层，新旧交替各测 10 次取中位数。

| 场景 | 原来 | 现在 |
|---|---:|---:|
| 默认 | 224.2 | 225.2 |
| `--viscosity 4` | 234.2 | 236.3 |
| `--mask assets/coffee.png` | 302.3 | 302.3 |
| `--size 512 --dye 1024` | 1613.7 | 1637.6 |

各行两组的范围都重叠。有障碍时数组池峰值从 12.9 MB 增加到 13.8 MB，因为两组采样位置不再共用一个数组。

### 第十七阶段历史测量

在 Windows、RTX 5070 上对照手动交换版本（基于 `0cd95df`）和自动管理版本（`3a0eede`）的 `main.vg`。以下数据包括当时的两个 CUDA 目标。五条路径各测七组存档，分别为 24/48 网格高度的第 1 至 4 步、12/24 黏性 8 的第 2 步、24/32 黏性 4 加咖啡障碍图的第 8 步、默认尺寸第 120 步。同一路径的新旧存档共 35 对，均逐字节相同。前五组还与 Python 双精度参考逐项比较，速度、压力和染料的最大绝对误差为 1.36 × 10⁻⁴，最大相对 L2 误差为 1.40 × 10⁻⁶。

默认 128 × 96 速度网格、512 × 384 染料网格，关闭窗口、存档和验证层。表中顺序均为手动 → 自动。耗时为每步微秒中位数，括号内为中位绝对偏差。GPU 各预跑一组，再交替测 15 对，每组 120 步，CPU 测 9 对。设 `$env:VG_PROFILE='1'`，运行各版本 `main.exe --frames 120`（Vulkan 加 `--device RTX`）。取 `program_us / 120`，包含建场和最终等待，排除编译、进程及设备初始化。旧版 CPU 参考和 CUDA 用相同计时逻辑复测。旧版原生 CPU 和原生 CUDA 用旧编译器生成的目标文件链接第十七阶段运行库，以补齐图片和输入库依赖。

| 路径 | µs/步 | 120 步内核派发 | 数组池峰值（字节） | 进程峰值工作集（MiB） |
|---|---:|---:|---:|---:|
| Vulkan | 344.7 (18.4) → 342.5 (15.8) | 3,147 → 3,147 | 5,308,544 → 5,308,544 | 77.88 → 77.90 |
| CUDA | 217.3 (8.5) → 205.8 (2.5) | 3,147 → 3,147 | 5,259,296 → 5,259,296 | 165.61 → 165.10 |
| 原生 CUDA | 214.7 (8.0) → 203.3 (2.9) | 3,147 → 3,147 | 5,259,296 → 5,259,296 | 163.94 → 163.88 |
| CPU 参考 | 3,716.9 (34.7) → 3,683.4 (9.3) | — | — | 10.14 → 10.20 |
| 原生 CPU | 4,219.9 (27.5) → 4,053.5 (39.6) | — | — | 10.18 → 10.18 |

数组池峰值只统计运行库管理的缓冲容量。进程峰值工作集另测 7 对，取 Windows `PeakWorkingSetSize` 的中位数。两项均不能代表完整显存占用。三条 GPU 路径默认场景均未增加派发或数组池峰值。CUDA 和原生 CUDA 耗时中位数都降低约 5.3%，15 对中分别有 13 对、11 对更快。原生 CPU 降低约 3.9%，Vulkan 和 CPU 参考的变化小于 1%。结果仅适用于本机这组输入。

加 `--viscosity 4` 后，新旧均为 3,267 次派发，峰值均减少 98,304 字节，恰好一份速度场。另测 9 对，Vulkan 为 365.0 (17.9) → 355.8 (31.4) µs/步，CUDA 为 244.0 (6.7) → 222.9 (7.8) µs/步。Vulkan 新版只有 4 对更快，不能据此判断提速。

## 复核

```powershell
$env:VG_TEST_VULKAN = 'RTX'
$env:VG_TEST_ALL_FRAMES = '1'
python -B -m unittest -v tests.test_fluid
```

[测试](../../tests/test_fluid.py) 使用独立 Python 双精度求解器核对 `cpu-ref` 和指定的 Vulkan 设备。速度和压力网格为 32 × 24，染料为 64 × 48。逐步核对前四步的全部场值，最大绝对误差要求小于 0.001，相对 L2 误差小于 0.0001。还验证黏性、障碍、记录、中断恢复、损坏输入和尺寸预算。设置 `VG_TEST_ALL_FRAMES` 时额外核对首版与扩展版在同一后端生成的完整存档字节。

若要对照上游，准备指定版本的 `script.js` 和支持 WebGL 2 的 Chromium 浏览器。下面的可选测试在独立临时配置中加载本地页面，校验源码指纹，固定输入和步长，跳过随机初始化、GUI 和可选后处理。

```powershell
git clone https://github.com/PavelDoGreat/WebGL-Fluid-Simulation.git build/webgl-fluid
git -C build/webgl-fluid checkout --detach a2d292931f19d9b3b9f564e23e6c32729d2121c3
.\vg.cmd build examples/fluid/first/main.vg --out dist/vulkan/fluid-first-main
python -B -m tests.compare_fluid build/webgl-fluid "C:\Program Files\Google\Chrome\Application\chrome.exe" dist/vulkan/fluid-first-main/main.exe
```

[对照程序](../../tests/compare_fluid.py) 每步报告最大绝对误差和相对 L2 误差。

### 首次移植的历史测量

以下数据来自第十四阶段，记录收录于 `0cd95df`。Windows RTX 5070 上，第 4 步 VG 与原版的速度、压力、染料相对 L2 误差分别约为 0.53%、1.02%、0.22%。WebGL 使用半精度纹理和硬件过滤，VG 使用 FP32 数组和显式插值。同一步的 VG Vulkan 输出与 Python 参考的三项相对误差均小于 0.000002。长期演化应单独评估，不能据此前四步保证长期逐点一致。

同台机器上，速度网格设为 128 × 96，染料网格设为 512 × 384，每组 108 步，预跑一组后取九组中位数。WebGL 约 0.058 ms/步，VG 首版 Vulkan 约 0.334 ms/步。前者在 Chrome ANGLE D3D11 的持续会话中计时，末尾读一个像素等待完成。后者每组重新进入 VG 主程序，计入建场、数组检查与等待，排除进程、管线创建和文件输出。两边均关闭显示。这里报告应用级时间，无法从该实验单独推断 GPU 内核性能。

首次移植时，原版注入、求解与调度片段合计 246 个非空非注释行，包含 34 处 uniform 设置和 8 处交换调用。VG 首版的求解器与对应的步进片段合计 122 行。范围为上游 `clearShader`、`splatShader` 到 `gradientSubtractShader`、`splat`、`correctRadius`、`step`，对照 `first/solver.vg` 和 `first/scene.vg` 中从选择场版本到平流的语句。两侧均不统计通用运行库、测试和界面。
