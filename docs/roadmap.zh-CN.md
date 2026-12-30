# 路线图

[English](roadmap.md)

下面列出值得继续研究的问题，尚无发布计划或交付承诺。当前可用的功能见[平台支持与限制](support.zh-CN.md)和[版本记录](releases.zh-CN.md)。

## 待研究的问题

| 方向 | 问题 |
|---|---|
| 并行循环 | 在遵守[快照规则](model.zh-CN.md)、报告写冲突的前提下，还有哪些数组读写方式可以原地更新？ |
| 重复计算 | 在[潮汐遗迹](process.zh-CN.md#复用潮汐遗迹的面表)中连续编辑几处地形后，什么时候记录受影响的格子比重算整个网格更省时？ |
| 不同设备上的性能 | 换一批处理器和输入规模，[矩阵布局和 CPU 调度策略](performance.zh-CN.md)的效果如何？ |
| 诊断 | 怎样通过[派发计划](cli.zh-CN.md#explain)更快找到导致等待或产生临时数组的那行源码？ |
| 分发 | 要把签名后的 [macOS 预览版](install.zh-CN.md#macos)放到另一台 Mac 上运行，还要满足哪些条件？ |

## 提供示例

如果遇到了这些限制，欢迎在 [GitHub Issues](https://github.com/Kaiyao-Ge/vg-api/issues) 中附上小程序，说明希望得到什么结果。讨论性能时，请一并提供设备、输入规模和[测量结果](performance.zh-CN.md#测量)。要在本机尝试修改，可参考[开发与测试](contributing.zh-CN.md)。
