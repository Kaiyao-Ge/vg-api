# 二维流体

本例移植了 Pavel Dobryakov 的 [WebGL Fluid Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/tree/a2d292931f19d9b3b9f564e23e6c32729d2121c3)，保留其 [MIT 许可](./LICENSE)，并加入图片障碍物、可调黏性、输入回放和状态恢复。应用逻辑和数值计算都用 VG 编写。

[viewer.vg](viewer.vg) 打开窗口，也可以离屏绘制，需要 Vulkan。[main.vg](main.vg) 只计算和存档，可选 `vulkan` 或 `native`。下列命令在仓库根目录执行。

## 运行与回放

打开窗口，加载障碍图并录制笔触：

```powershell
.\vg build examples/simulation/fluid/viewer.vg --out dist/vulkan/fluid-viewer
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --mask assets/coffee.png --record brush.bin --save end.bin
```

按住左键拖动注入染料与动量。按住 ↑ 或 ↓ 可改变黏性，按 Esc 结束并写出指定存档。默认每 54 步循环一组演示笔触，`--quiet` 只保留手动输入。屏幕与网格均为约 4∶3。网格行号从下向上，读图和读取鼠标时分别转换坐标。

```powershell
# 以同一张障碍图从第 0 步开始回放。无须再次打开窗口。
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --headless --mask assets/coffee.png --replay brush.bin --preview replay.png --save replay.bin

# 从终点继续计算 60 步。初始场、障碍和参数来自存档。
.\vg run examples/simulation/fluid/main.vg --target vulkan --out dist/vulkan/fluid-main -- --device RTX --load end.bin --frames 60 --save more.bin

# 在没有 GPU 的机器上运行小规模计算。
.\vg run examples/simulation/fluid/main.vg --target native --out dist/native/fluid-main -- --size 24 --dye 48 --frames 4 --save cpu.bin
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

[求解器](solver.vg) 只声明一份速度、压力和染料。每轮 Jacobi 用 `relax(grid,rhs,&p)` 更新压力。每格读取本轮开始时的四邻压力，下一轮自动读新值。速度平流结束后，染料平流立即读到新速度。障碍、黏性、显示和存档使用相同的变量，无须根据步数选缓冲。

运行 `.\vg build examples/simulation/fluid/main.vg --target vulkan --dump-plan` 可查看每个内核的源码位置和缓冲决策。六处邻域更新均标为 `overwrite`，直接写满下一版本，无须复制旧数据。`preserve` 表示需要保留旧内容，`check writers` 表示运行时检查重复写入。后两种情况在本例中都没有出现。

## 复核

```powershell
$env:VG_TEST_VULKAN = 'RTX'
python -m tests test_fluid
```

[测试](../../../tests/test_fluid.py) 使用独立 Python 双精度求解器核对 `native` 和指定的 Vulkan 设备。速度和压力网格为 32 × 24，染料为 64 × 48。逐步核对前四步的全部场值，最大绝对误差要求小于 0.001，相对 L2 误差小于 0.0001。还验证黏性、障碍、记录、中断恢复、损坏输入和尺寸预算。

若要对照上游，准备指定版本的 `script.js` 和支持 WebGL 2 的 Chromium 浏览器。下面的可选测试在独立临时配置中加载本地页面，校验源码指纹，固定输入和步长，跳过随机初始化、GUI 和可选后处理。

```powershell
git clone https://github.com/PavelDoGreat/WebGL-Fluid-Simulation.git build/webgl-fluid
git -C build/webgl-fluid checkout --detach a2d292931f19d9b3b9f564e23e6c32729d2121c3
.\vg build examples/simulation/fluid/main.vg --out dist/vulkan/fluid-main
python -B -m tests.compare_fluid build/webgl-fluid "C:\Program Files\Google\Chrome\Application\chrome.exe" dist/vulkan/fluid-main/main.exe
```

[对照程序](../../../tests/compare_fluid.py) 每步报告最大绝对误差和相对 L2 误差。WebGL 使用半精度纹理和硬件过滤，VG 使用 32 位浮点数组和显式插值，因此两者不会逐位相同。
