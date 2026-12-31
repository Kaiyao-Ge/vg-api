# 编辑器支持

[English](editor.md)

## VS Code

[VG 编译器](install.zh-CN.md)已内置语言服务器，支持语言服务器协议（LSP）。不带参数运行编译器，查看帮助中是否列出 `vg lsp`。如果没有，请更新 VG 或从源码编译。在 VS Code 1.82 及以上版本中，**VG** 扩展会自动启动服务器，提供诊断、补全和跳转。

### 安装扩展

从 [Releases](https://github.com/Kaiyao-Ge/vg-api/releases) 的 **Assets** 下载 `vg-language.vsix`。Windows 和 Linux 用户还需下载并解压对应的编译器压缩包 `vg-windows-x64.zip` 或 `vg-linux-x64.tar.gz`。在 Apple 芯片 Mac 上，[从源码编译 macOS arm64 开发预览版](install.zh-CN.md#macos)后可以使用同一个 VSIX。扩展已包含语言客户端，无需另装 Node.js 或 npm。

在 **扩展 → … → 从 VSIX 安装…** 中选中 `vg-language.vsix`，或在下载目录中运行以下命令。

```sh
code --install-extension ./vg-language.vsix --force
```

**从源码打包 VSIX 时**，请准备较新版本的 Node.js 和 npm（已用 Node.js 24 和 npm 11 验证）。从仓库根目录执行以下命令。如果还没有 `build` 目录，先运行 `mkdir build`。npm 会下载客户端和打包工具。

```sh
cd editors/vscode
npm ci
npm run package
cd ../..
```

按上面的方法安装 `build/vg-language.vsix`。如果 PATH 中有 `code`，也可以在仓库根目录执行下面的命令，已有旧版时会覆盖安装。升级后，在命令面板中运行 **开发人员: 重新加载窗口**（Developer: Reload Window）。

```sh
code --install-extension ./build/vg-language.vsix --force
```

### 启用语言服务器

打开你信任的项目文件夹。在设置中搜索 `vg.executable`，在 **VG › Executable** 中填写编译器的绝对路径。从源码编译时，Windows 下用 `build/vg/vg.exe`，Linux 和 macOS 下用 `build/vg/vg`。请勿填写仓库根目录的 `vg.cmd` 或 `vg` 启动脚本。保留配套的标准库目录 `lib/`。如果 VS Code 可以从 PATH 找到编译器，直接填 `vg` 即可。扩展会自动添加 `lsp` 参数。

路径默认留空。路径为空或工作区未受信任时，只提供语法高亮。修改 VG 设置后，扩展会自动重启语言客户端。

### 试着跳转到 C++

打开 VG 仓库根目录或解压后的 `vg` 文件夹。运行 **首选项: 打开工作区设置(JSON)**，把下面的路径改为实际安装路径。如果文件里已有设置，请把这两项加到原有的大括号内，相邻设置之间用逗号隔开。若已有 `vg.entries` 列表，请先清空再试这个例子。

```json
{
    "vg.executable": "D:/vg-api/build/vg/vg.exe",
    "vg.entry": "examples/simulation/thermal/viewer.vg"
}
```

打开 `examples/simulation/thermal/viewer.vg`。悬停在 `beginOutput` 中的 `previewPath` 上，可查看 C 原型和实现位置。右击函数名，试试以下命令。

| 菜单命令 | 预期结果 |
|---|---|
| **转到定义**（F12） | `lib/image.vg` 中的 `extern cpu` 声明 |
| 在调用处或声明处选择 **转到实现** | `lib/image.cpp` 中的 `vg_lib_previewPath` 函数体 |
| 在 C++ 的 `vg_lib_previewPath` 上选择 **转到定义** | 回到 VG 声明 |
| **查找所有引用**（Shift+F12） | 各入口里的调用。客户端要求包含声明时，还会列出 VG 声明和 C++ 定义 |

在 VG 文件中按 Ctrl+Space 可以触发补全。打开 `examples/simulation/thermal/simulation.vg`，在调用 `afterFrame` 的地方按 F12。按上面的入口设置，会跳到 `viewer.vg`。

## 选择程序和模块

大项目建议在 **VG › Entry** 中指定当前程序，或在 **VG › Entries** 中列出几个常用入口，省去目录扫描。相对路径从工作区的第一个文件夹算起。要在实际使用环境中检查共享文件，请指定导入它的程序。对于供 C++ 调用的模块，请列出导出函数。

两项都留空时，VG 按照 [vg check](cli.zh-CN.md#check) 的规则寻找程序，包括未纳入版本控制的源码，再为用到已打开文件的程序建立索引。找不到所属程序或只打开标准库文件时，只提供局部查询。要查调用方，请打开程序或指定入口。

非空的 `vg.entries` 优先于 `vg.entry`。试用下面的配置时，请保留原来的 `vg.executable`。每个入口都可以覆盖 `vg.target`（默认 `vulkan`）和 `vg.exports`（默认为空）。 目标用于静态检查，没有显卡也能检查 Vulkan 程序。只打算用 CPU 运行时，把 `vg.target` 设为 `native`，就能提前发现不支持的图形操作和 `gpu` 函数中的向量运算。

```json
{
    "vg.entries": [
        "examples/simulation/thermal/main.vg",
        "examples/simulation/thermal/viewer.vg",
        {
            "entry": "examples/simulation/thermal/plate.vg",
            "target": "native",
            "exports": ["measure", "advance"]
        }
    ]
}
```

现在在同一处 `afterFrame` 调用上按 F12，会同时看到 `main.vg` 和 `viewer.vg` 中的定义。修改共享文件时，两个程序都会更新。诊断会标出入口、目标和导出函数。模块导出 `measure` 和 `advance` 给 C++ 使用。若要加上 `display`，还需把这个模块的目标改成 `vulkan`。

## 在自己的 C 和 C++ 文件中跳转

**请显式指定 `vg.entry` 或 `vg.entries`**。自动发现模式会忽略 `vg.native` 和 `vg.hosts`。在 `vg.native` 中列出实现 `extern cpu` 的源文件，在 `vg.hosts` 中列出调用模块导出函数的 C++ 文件。路径可以是绝对路径，也可以相对于第一个工作区文件夹。每个入口都可以用 `native` 和 `hosts` 覆盖默认设置，传空数组即可清空。打开源码仓库后，可试用下面的跨语言测试。

```json
{
    "vg.entries": [{
        "entry": "tests/hosts/bridge/app.vg",
        "exports": ["change"],
        "native": ["tests/hosts/bridge/main.cpp"],
        "hosts": ["tests/hosts/bridge/main.cpp"]
    }]
}
```

直接打开 `main.cpp`，在 `m.change` 上选择 **转到定义** 可找到导出的 `change`，在 `vg_ext_scale` 上执行同一命令可找到 `scale` 的 VG 声明。在 VG 中查找 `change` 的引用，可看到两处宿主调用。无需事先生成头文件或构建模块。这两项配置只指定导航所用的源码。

服务器识别直接写出的 C 接口定义，以及已知模块对象上的调用，例如 `vg::run` 回调参数上的调用。它跳过条件编译代码，不展开宏，不推断任意 C++ 类型，也不验证实现能否链接。查询范围限于编译器的 `lib/*.cpp` 和指定的文件。C++ 扩展可以同时提供自己的查询结果。

## 诊断与常见问题

VG 会合并连续的修改，用索引回答查询。打开的文件以编辑器内的内容为准，关闭后恢复读取磁盘。源码不完整时，部分定义或补全项可能暂时不可用。保存或暂停输入约一秒后，后台开始完整静态检查。检查结束后，每个入口的警告和首条错误（如有）会替换该入口的即时诊断。`steady` 无法生效时，语言服务器会在声明处的变量名上标出 `W0101`（LSP `severity` 为 2）。服务器丢弃过期结果，不构建或运行程序。

要和 [vg check](cli.zh-CN.md#check) 的结果对照，请先保存所有文件，使用相同的入口、目标和导出函数。以上面的 `viewer.vg` 为例，在 VG 仓库根目录或解压后的 `vg` 文件夹中用 PowerShell 执行下面的命令（Linux 和 macOS 下用 `./vg`）。第二条命令会在 JSON 报告中列出[派发计划](cli.zh-CN.md#explain)。

```powershell
.\vg check examples/simulation/thermal/viewer.vg
.\vg check examples/simulation/thermal/viewer.vg --plan
```

| 现象 | 排查方法 |
|---|---|
| 只有语法高亮 | 把文件保存为 `.vg`，确认语言模式是 **VG**、工作区已受信任且已填写 `vg.executable`。 |
| 提示 `Cannot start VG language support` | 不带参数运行配置的可执行文件。确认帮助中列出 `vg lsp`，配套的 `lib/prelude.vg` 存在，设置文件的 JSON 语法正确。 |
| F12 跳到了别的程序 | 检查工作区的第一个文件夹和当前的 `vg.entries`。设置 `"vg.entries": []` 可恢复使用 `vg.entry`。 |
| F12 只跳到 `extern cpu` 声明 | 选择 **转到实现**。若某个入口找不到定义或有多处定义，悬停提示会说明跳过该入口的原因。请核对参与查询的原生源文件。 |

## 其他客户端

其他客户端可以通过标准输入输出启动 `vg lsp`，按 LSP 格式传输消息，使用文件 URI 和 UTF-16 位置。设置 `rootUri`，在 `initializationOptions` 中传入不带 `vg.` 前缀的 `entry`、`entries`、`target` 和 `exports`。通过 `workspace/didChangeConfiguration` 替换这些设置，通过 `workspace/didChangeWatchedFiles` 通知磁盘变化。支持增量修改和全文替换。

可选请求 `vg/stats` 返回工作区修订号和各入口的统计。`files`、`declarations` 和 `functions` 分别是最近一次索引更新时重新处理的文件、声明和函数数量。`updates` 和 `checks` 分别统计索引更新次数和已采纳结果的完整检查次数。入口发现和导入预查不计入这些数字。

跨语言查询还可传入 `native` 和 `hosts`。服务器在 `capabilities.experimental.vgSources` 中返回相关文件 URI。按 VG 文件相同的方式同步这些缓冲区，向 C/C++ 位置发送 `textDocument/definition` 和 `textDocument/references`，向 VG 外部函数发送 `textDocument/implementation`。修改原生文件只更新受影响的源码位置，不触发 VG 检查。
