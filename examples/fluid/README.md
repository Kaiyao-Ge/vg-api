# 二维流体

本例移植了 Pavel Dobryakov 的 [WebGL Fluid Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/tree/a2d292931f19d9b3b9f564e23e6c32729d2121c3)，保留 [MIT 许可](LICENSE)。[首版](first/) 可以单独运行。[扩展版](application.vg) 复用原来的求解器，加入图片障碍物、可调黏性、输入回放和状态恢复。应用逻辑和数值计算都用 VG 编写。原生库处理 PNG、字节读写和系统输入。

在仓库根目录执行下列命令。依赖和其他平台说明见[项目首页](../../README.md)。窗口仅支持 Windows Vulkan。除了窗口，Vulkan 还支持离屏绘制。三个后端均可独立运行计算入口。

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
.\vg.cmd run examples/fluid/main.vg --target cuda --out dist/cuda/fluid-main -- --load end.bin --frames 60 --save more.bin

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

[首版求解器](first/solver.vg) 保留上游[计算顺序](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/blob/a2d292931f19d9b3b9f564e23e6c32729d2121c3/script.js#L1231-L1294)。笔触同时给速度和染料增加高斯分布。计算旋度、涡量约束和散度，将上轮压力乘 0.8，再做 20 轮 Jacobi 迭代。减去压力梯度后，先平流速度，再用新速度输运染料。双线性插值使用单元中心，反向采样在网格边界夹取。保留两份场避免邻域读写冲突，VG 安排绑定、传输和等待。

[有障碍的计算](boundary.vg) 把固体邻居指向当前单元。边界的压力取本格值，求散度时镜像法向速度。回溯途中按小步检测障碍，首次遇到固体就停下。速度和染料依次复用同一份采样位置数组。这个方法适合演示，缺少连续几何求交和严格的质量守恒保证。[显示](viewer.vg) 根据染料梯度做局部光照，未移植原版的 GUI、辉光和光束后处理。

[文件格式](state.vg) 使用小端 binary32。存档前 8 项为 `1401, 1, w, h, dw, dh, nextStep, settings`。设置值为黏性参数，关闭演示时再加 32。随后每个速度单元四项 `vx, vy, pressure, solid`，每个染料单元三项 `r, g, b`。事件文件每步九项 `step, viscosity, x, y, dx, dy, r, g, b`。位置归一化，x 为 −1 表示无笔触。检查尺寸、长度、步号、数值范围和有限性，格式没有校验和。

## 复核

```powershell
$env:VG_TEST_CUDA = '1'
$env:VG_TEST_VULKAN = 'RTX'
$env:VG_TEST_ALL_FRAMES = '1'
python -B -m unittest -v tests.test_fluid
```

[测试](../../tests/test_fluid.py) 使用独立 Python 双精度求解器。速度和压力网格为 32 × 24，染料为 64 × 48。逐步核对前四步的全部场值，最大绝对误差要求小于 0.001，相对 L2 误差小于 0.0001。还验证黏性、障碍、记录、中断恢复、损坏输入和尺寸预算。设置 `VG_TEST_ALL_FRAMES` 时额外核对首版与扩展版在同一后端生成的完整存档字节。

若要对照上游，准备指定版本的 `script.js` 和支持 WebGL 2 的 Chromium 浏览器。下面的可选测试在独立临时配置中加载本地页面，校验源码指纹，固定输入和步长，跳过随机初始化、GUI 和可选后处理。

```powershell
git clone https://github.com/PavelDoGreat/WebGL-Fluid-Simulation.git build/webgl-fluid
git -C build/webgl-fluid checkout --detach a2d292931f19d9b3b9f564e23e6c32729d2121c3
.\vg.cmd build examples/fluid/first/main.vg --out dist/vulkan/fluid-first-main
python -B -m tests.compare_fluid build/webgl-fluid "C:\Program Files\Google\Chrome\Application\chrome.exe" dist/vulkan/fluid-first-main/main.exe
```

[对照程序](../../tests/compare_fluid.py) 每步报告最大绝对误差和相对 L2 误差。Windows RTX 5070 上，第 4 步 VG 与原版的速度、压力、染料相对 L2 误差分别约为 0.53%、1.02%、0.22%。WebGL 使用半精度纹理和硬件过滤，VG 使用 FP32 数组和显式插值。同一步的 VG Vulkan 输出与 Python 参考的三项相对误差均小于 0.000002。长期演化应单独评估，不能据此前四步保证长期逐点一致。

同台机器上，速度网格设为 128 × 96，染料网格设为 512 × 384，每组 108 步，预跑一组后取九组中位数。WebGL 约 0.058 ms/步，VG 首版 Vulkan 约 0.334 ms/步。前者在 Chrome ANGLE D3D11 的持续会话中计时，末尾读一个像素等待完成。后者每组重新进入 VG 主程序，计入建场、数组检查与等待，排除进程、管线创建和文件输出。两边均关闭显示。这里报告应用级时间，无法从该实验单独推断 GPU 内核性能。

同一版本上，原版注入、求解与调度片段合计 246 个非空非注释行，包含 34 处 uniform 设置和 8 处交换调用。VG 的求解器与对应的步进片段合计 122 行。范围为上游 `clearShader`、`splatShader` 到 `gradientSubtractShader`、`splat`、`correctRadius`、`step`，对照 `first/solver.vg` 和 `first/scene.vg` 中从选择场版本到平流的语句。两侧均不统计通用运行库、测试和界面。VG 仍要管理数据版本，新增一种输运场还会涉及函数签名、调用点和存档格式。
