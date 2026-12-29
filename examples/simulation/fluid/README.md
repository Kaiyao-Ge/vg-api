# Two-dimensional fluid

[中文](README.zh-CN.md)

This example is ported from [WebGL Fluid Simulation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/tree/a2d292931f19d9b3b9f564e23e6c32729d2121c3) by Pavel Dobryakov and keeps its [MIT license](./LICENSE). It adds obstacles from a picture, adjustable viscosity, input replay and restoring a saved state. The application logic and the numerical computation are both written in VG.

[viewer.vg](viewer.vg) opens a window and can also draw headless. It needs Vulkan. [main.vg](main.vg) only computes and writes checkpoints, with either `vulkan` or `native`. Run the commands below in the downloaded folder `vg` or in the root of the repository.

## Running and replaying

Open a window, load an obstacle picture and record the brush strokes. The commands below use PowerShell. Omit `--device RTX` to use the default Vulkan device, or replace `RTX` with part of your device name.

```powershell
.\vg build examples/simulation/fluid/viewer.vg --out dist/vulkan/fluid-viewer
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --mask assets/coffee.png --record brush.bin --save end.bin
```

Drag with the left button held down to inject dye and momentum. Hold ↑ or ↓ to change the viscosity. Press Esc to finish and write the specified checkpoint. A set of demonstration strokes repeats every 54 steps. A manual stroke takes precedence on that step. Use `--quiet` to disable the demonstration. The viewer always renders at 1440×1080. The simulation grids can have different resolutions. Row zero is at the bottom, so both the mouse and the picture need a vertical coordinate flip.

```powershell
# Replay headless from step 0 with the same obstacle picture.
.\dist\vulkan\fluid-viewer\viewer.exe --device RTX --headless --mask assets/coffee.png --replay brush.bin --preview replay.png --save replay.bin

# Compute 60 more steps from the end. The initial fields, obstacles and parameters come from the checkpoint.
.\vg run examples/simulation/fluid/main.vg --target vulkan --out dist/vulkan/fluid-main -- --device RTX --load end.bin --frames 60 --save more.bin

# Run a small computation on the CPU.
.\vg run examples/simulation/fluid/main.vg --target native --out dist/native/fluid-main -- --size 24 --dye 48 --frames 4 --save cpu.bin
```

| Option | Meaning |
|---|---|
| `--size H`, `--dye D` | Height of the velocity grid and of the dye grid, 96 and 384 by default. The upper limits are 512 and 1024, the lower limit is 2. The width is 4/3 of the height, rounded to the nearest integer |
| `--frames N` | Number of steps to advance in this run. The simulation time step is fixed at 1/60 second. By default, a headless run takes 120 steps, a window runs until it is closed, and a replay runs to the end of the recording |
| `--mask path.png` | Obstacle picture, a PNG file, scaled to the grid with nearest-neighbor sampling. A position is solid if the mean of RGB multiplied by the normalized opacity reaches 160. At most 4096 pixels per side and 4,194,240 pixels in total |
| `--viscosity K` | The explicit diffusion coefficient per step is K/100, where K is an integer from 0 to 24. The default is 0 |
| `--record path`, `--replay path` | Record or read the actual brush stroke and viscosity of each step. The two options are mutually exclusive. A replay ignores live input |
| `--save path`, `--load path` | Save at exit or load at startup. When loading, you cannot also specify the sizes, the obstacle picture or the viscosity |
| `--preview path.png` | File name of the last frame when `viewer.vg` runs headless, `fluid.png` by default |

A recording saves only events. Replay from the same initial conditions, including the mask. To resume a partial replay, supply both the checkpoint and the original recording. The program subtracts the first recorded step from the checkpoint’s next step to find the next event. For example, a checkpoint at step 60 resumes at row 20 of a recording that starts at step 40, counting rows from zero.

Each recording has at most 1 million steps, and the absolute step number is at most 10 million. Use a separate output path for each file. Saving writes the header first and then appends the fields, so an interrupted save can leave an incomplete checkpoint. When you distribute the program, keep the resources, the runtime libraries and the license next to the executable.

## Algorithm and data

The [solver](solver.vg) keeps the [order of computation](https://github.com/PavelDoGreat/WebGL-Fluid-Simulation/blob/a2d292931f19d9b3b9f564e23e6c32729d2121c3/script.js#L1231-L1294) of the upstream project. A brush stroke changes the velocity and the dye at the same time. Its effect decreases from the center outward as a Gaussian function. The solver computes the curl, the vorticity confinement and the divergence, multiplies the pressure of the previous step by 0.8, and then runs 20 Jacobi iterations. After subtracting the pressure gradient, it first advects the velocity, then transports the dye with the new velocity.

Bilinear interpolation uses cell centers. If the position of a backward sample is outside the grid, the value at the boundary is used. During advection, the velocity is divided by 1+0.2/60 in each step and the dye is multiplied by 60/61. After the input stops, the flow therefore gradually slows down and the colors gradually fade.

The [computation with obstacles](boundary.vg) uses the value of the cell itself when the neighboring cell is solid. For the pressure, it uses the pressure of the cell itself instead of the pressure of the neighbor. For the divergence, it negates the velocity perpendicular to the boundary. The backtrace checks for obstacles in small steps and stops when it first meets a solid cell. The sampling positions of the velocity and of the dye are each stored in an array that is kept between steps. This method detects obstacles on the grid. It does not compute intersections with the true outline of the obstacle, and it does not strictly guarantee conservation of mass. The [display](viewer.vg) computes local lighting from the gradient of the dye. The GUI, the bloom and the sunrays post-processing of the original are not ported.

The [file format](state.vg) uses little-endian binary32. The first 8 values of a checkpoint are `1401, 1, w, h, dw, dh, nextStep, settings`. The settings value is the viscosity parameter, plus 32 if the demonstration is off. Then follow four values for each velocity cell, `vx, vy, pressure, solid`, and three values for each dye cell, `r, g, b`. An event file has nine values per step, `step, viscosity, x, y, dx, dy, r, g, b`. Positions are normalized, and an x of −1 means that there is no brush stroke. Reading checks the sizes, lengths, step numbers and value ranges, and rejects NaN and infinity.

## Field versions are managed automatically

In the [solver](solver.vg), velocity, pressure and dye each have only one variable. Each Jacobi iteration updates the pressure with `relax(grid,rhs,&p)`. Each cell reads the pressure that its four neighbors had at the start of the iteration, and the next iteration reads the new values. After the velocity advection finishes, the dye advection reads the new velocity. Obstacles, viscosity, display and checkpoints also use these variables.

Run `.\vg build examples/simulation/fluid/main.vg --target vulkan --dump-plan` to see the source locations and storage decisions. Look for `overwrite` in `relax`, `diffuse`, both loops in `advect`, `moveFlow` and `moveInk`. Each reads its neighbors from the old version and fills a separate new version, saving a copy. A run uses either `advect` for an empty mask or `moveFlow` and `moveInk` for obstacles. With obstacles, `diffuse` also clears velocity inside walls, even at zero viscosity. See [Performance and storage](../../../docs/performance.md#what-the-compiler-optimizes).

## Verification

These optional tests use `tests/` in the [source repository](../../../docs/contributing.md#running-the-tests). Run them from the repository root after building VG with Vulkan support. Replace `RTX` with part of your device name.

```powershell
$env:VG_TEST_VULKAN = 'RTX'
python -m tests test_fluid
```

The [test](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/test_fluid.py) checks `native` and the specified Vulkan device against a separately written Python solver in double precision. The velocity and pressure grids are 32 × 24, and the dye grid is 64 × 48. All field values of the first four steps are checked step by step. The maximum absolute error must be less than 0.001 and the relative L2 error less than 0.0001. The test also verifies viscosity, obstacles, recording, resuming after an interruption, damaged input and the size limits.

To compare with the upstream project, prepare the specified version of `script.js` and a Chromium browser that supports WebGL 2. The optional test below loads a local page in a separate temporary profile, verifies the hash of the source code, fixes the input and the time step, and skips the random initialization, the GUI and the optional post-processing.

```powershell
git clone https://github.com/PavelDoGreat/WebGL-Fluid-Simulation.git build/webgl-fluid
git -C build/webgl-fluid checkout --detach a2d292931f19d9b3b9f564e23e6c32729d2121c3
.\vg build examples/simulation/fluid/main.vg --out dist/vulkan/fluid-main
python -B -m tests.compare_fluid build/webgl-fluid "C:\Program Files\Google\Chrome\Application\chrome.exe" dist/vulkan/fluid-main/main.exe
```

The [comparison program](https://github.com/Kaiyao-Ge/vg-api/blob/main/tests/compare_fluid.py) reports the maximum absolute error and the relative L2 error of each step. WebGL uses half-precision textures and hardware filtering. VG uses 32-bit floating-point arrays and explicit interpolation. The two results differ slightly.
