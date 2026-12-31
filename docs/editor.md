# Editor support

[中文](editor.zh-CN.md)

## VS Code

The [VG compiler](install.md) includes a language server (LSP). Run the compiler without arguments and look for `vg lsp` in its help. If it is missing, update VG or build it from source. The **VG** extension for VS Code 1.82 or later starts the server for diagnostics, completion and navigation.

### Install the extension

Download `vg-language.vsix` from **Assets** on [Releases](https://github.com/Kaiyao-Ge/vg-api/releases). On Windows or Linux, also download and unpack `vg-windows-x64.zip` or `vg-linux-x64.tar.gz`. On Apple silicon, [build the macOS arm64 developer preview from source](install.md#macos) and use the same VSIX. The extension includes the language client and needs no separate Node.js or npm installation.

Select `vg-language.vsix` in **Extensions → … → Install from VSIX…** or run this command in the download folder.

```sh
code --install-extension ./vg-language.vsix --force
```

**To build the VSIX from source**, use a recent Node.js with npm (tested with Node.js 24 and npm 11). Start in the repository root. If there is no `build` directory yet, run `mkdir build` first. npm downloads the client and packaging tools.

```sh
cd editors/vscode
npm ci
npm run package
cd ../..
```

Install `build/vg-language.vsix` as above, or run the following from the repository root if `code` is on PATH. The same command replaces an older extension. After upgrading, run **Developer: Reload Window** from the Command Palette.

```sh
code --install-extension ./build/vg-language.vsix --force
```

### Enable the language server

Open a project folder you trust. In Settings, search for `vg.executable` and enter the absolute path of the compiler under **VG › Executable**. For a source build, use `build/vg/vg.exe` on Windows or `build/vg/vg` on Linux or macOS. Avoid the repository's top-level `vg.cmd` and `vg` scripts. Keep the standard library (`lib/`) in place. If VS Code can find the compiler on PATH, enter just `vg`. The extension adds the `lsp` argument.

The default is an empty path. With this default or in an untrusted workspace, only syntax highlighting is available. Changing VG settings restarts the language client automatically.

### Try a jump to C++

Open the VG repository root or the unpacked `vg` folder. In **Preferences: Open Workspace Settings (JSON)**, adjust the path below for your installation. If the file already contains settings, add the two properties inside the existing braces, separating adjacent properties with commas. Clear any previous `vg.entries` list for this example.

```json
{
    "vg.executable": "D:/vg-api/build/vg/vg.exe",
    "vg.entry": "examples/simulation/thermal/viewer.vg"
}
```

Open `examples/simulation/thermal/viewer.vg`. Hover over `previewPath` in `beginOutput` to see its C prototype and implementation location. Right-click the name to try these commands.

| Command | Expected result |
|---|---|
| **Go to Definition** (F12) | The `extern cpu` declaration in `lib/image.vg` |
| **Go to Implementations** on the call or declaration | The body of `vg_lib_previewPath` in `lib/image.cpp` |
| **Go to Definition** on `vg_lib_previewPath` in C++ | Back to the VG declaration |
| **Find All References** (Shift+F12) | Calls across the selected entries, plus the VG declaration and C++ definition if the client includes declarations |

In a VG file, use Ctrl+Space for completion. Open `examples/simulation/thermal/simulation.vg` and press F12 on the call to `afterFrame`. With the entry above, it takes you to `viewer.vg`.

## Choosing programs and modules

For large projects, set **VG › Entry** to the program you work on or **VG › Entries** to a short list. This avoids scanning the tree. Relative paths start at the first workspace folder. To check a shared file in context, select the program that imports it. For a module called from C++, list its exports.

With both settings empty, VG discovers programs as in [vg check](cli.md#check), including untracked sources, then indexes programs that use open files. A file without a matching program gets local queries only. Opening a standard library file alone also keeps the search local. To include callers, open a program or set its entry.

A nonempty `vg.entries` replaces `vg.entry`. Keep your `vg.executable` setting when trying the following examples. Each item can override `vg.target` (default `vulkan`) and `vg.exports` (default empty). The target controls static checks, so you can check a Vulkan program without a GPU. When developing for the CPU alone, set `vg.target` to `native` to catch unsupported graphics and vector operations in `gpu` functions.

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

Now F12 on the same call to `afterFrame` shows both `main.vg` and `viewer.vg`. Editing the shared file updates both programs. Diagnostics identify the entry, target and exports. The module exports `measure` and `advance` for C++. Adding `display` also requires changing its target to `vulkan`.

## Your own C and C++ files

**Set `vg.entry` or `vg.entries` explicitly**. Automatic discovery ignores `vg.native` and `vg.hosts`. List files implementing `extern cpu` under `vg.native` and C++ files calling module exports under `vg.hosts`. Paths can be absolute or relative to the first workspace folder. Each entry can replace these defaults with `native` and `hosts`, including an empty array to clear a list. With the source repository open, try the bridge test.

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

Open `main.cpp` first. **Go to Definition** on `m.change` finds the exported `change` function. On `vg_ext_scale` it finds the VG declaration of `scale`. From VG, find references to `change` to see both calls. No generated header or module build is needed. These settings only select sources for navigation.

The server recognizes direct C definitions and calls on known module receivers such as the parameter of a `vg::run` callback. It skips conditional code and does not expand macros, infer arbitrary C++ types or verify that a definition links. Only the compiler's `lib/*.cpp` and the selected files participate. Your C++ extension can supply additional results.

## Diagnostics and troubleshooting

VG groups rapid edits and answers queries from the index. Open buffers take precedence over disk contents until you close them. While code is incomplete, some definitions or suggestions can be unavailable. Saving or pausing for about a second starts a full static check in the background. The warnings and first error (if any) for each entry replace its provisional diagnostics. When `steady` cannot take effect, the server reports `W0101` at the declared variable's name with LSP `severity` 2. The server discards superseded results. It never builds or runs a program.

To compare with [vg check](cli.md#check), save all files and use the same entry, target and exports. For the viewer example, run the following in PowerShell from the VG repository root or the unpacked `vg` folder (use `./vg` on Linux and macOS). The second command includes the [dispatch plan](cli.md#explain) in JSON.

```powershell
.\vg check examples/simulation/thermal/viewer.vg
.\vg check examples/simulation/thermal/viewer.vg --plan
```

| Symptom | What to check |
|---|---|
| Only highlighting works | Save the file with a `.vg` extension. Check that the language mode is **VG**, the workspace is trusted and `vg.executable` is set. |
| `Cannot start VG language support` | Run the configured executable without arguments. Check that its help lists `vg lsp`, that `lib/prelude.vg` is in place and that settings JSON has no syntax errors. |
| F12 finds an unexpected program | Check the first workspace folder and the active `vg.entries` list. Use `"vg.entries": []` to restore `vg.entry`. |
| F12 stops at an `extern cpu` declaration | Choose **Go to Implementations**. If a definition is missing or ambiguous, hover explains why the server skips that entry. Check the selected native sources. |

## Other clients

Other clients can start `vg lsp` over standard input and output using LSP framing, file URIs and UTF-16 positions. Set `rootUri` and pass `entry`, `entries`, `target` and `exports` without the `vg.` prefix in `initializationOptions`. Send `workspace/didChangeConfiguration` to replace these settings and `workspace/didChangeWatchedFiles` for disk changes. Both incremental and full-document changes are accepted.

The optional `vg/stats` request reports the workspace revision and one row per entry. `files`, `declarations` and `functions` count work redone in the latest index update. `updates` and `checks` count index updates and completed checks accepted for the entry. Discovery and import scans are separate from these counts.

For cross-language navigation, also pass `native` and `hosts`. The server advertises file URIs in `capabilities.experimental.vgSources`. Synchronize those files like VG buffers and send `textDocument/definition` and `textDocument/references` for C/C++ positions. Use `textDocument/implementation` for a VG external function. Native edits invalidate the affected source locations without scheduling a VG check.
