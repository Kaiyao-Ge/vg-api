# VG for VS Code

The [VG compiler](https://github.com/kaiyao-ge/vg-api/blob/main/docs/install.md) includes the language server. The extension starts `vg lsp` for diagnostics, hover, completion and navigation in VS Code 1.82 or later.

## Install or update

Download `vg-language.vsix` from **Assets** on [GitHub Releases](https://github.com/Kaiyao-Ge/vg-api/releases). On Windows or Linux, also download and unpack `vg-windows-x64.zip` or `vg-linux-x64.tar.gz`. On Apple silicon, [build the macOS arm64 developer preview from source](https://github.com/kaiyao-ge/vg-api/blob/main/docs/install.md#macos) and use the same VSIX.

In the Extensions view, choose **… → Install from VSIX…** and select `vg-language.vsix`, or run `code --install-extension ./vg-language.vsix --force` in the download folder. After upgrading, run **Developer: Reload Window**.

## Package from source

Only packaging the extension requires Node.js and npm. Run these commands from the VG repository root. If there is no `build` directory yet, run `mkdir build` first. The last command installs or replaces the extension. If `code` is unavailable, select `build/vg-language.vsix` in VS Code instead.

```sh
cd editors/vscode
npm ci
npm run package
cd ../..
code --install-extension ./build/vg-language.vsix --force
```

## Get started

1. Open a project folder you trust. Run the compiler without arguments and check that its help lists `vg lsp`.
2. In Settings, set **VG › Executable** (`vg.executable`) to the compiler's absolute path or `vg` if it is on PATH. For a source build, use `build/vg/vg.exe` on Windows or `build/vg/vg` on Linux and macOS. Avoid the top-level wrapper scripts. Leave out the `lsp` argument. An empty setting or an untrusted workspace gives you syntax highlighting only.
3. With the VG repository open, set **VG › Entry** to `examples/simulation/thermal/viewer.vg` and leave **VG › Entries** empty. Open that file and hover over `previewPath`. **Go to Definition** (F12) opens its declaration in `lib/image.vg`. **Go to Implementations** opens `vg_lib_previewPath` in `lib/image.cpp`.

For large projects, select one entry or a short list to avoid scanning the workspace. A nonempty `vg.entries` overrides `vg.entry`. Leave both empty to discover programs. Relative paths start at the first workspace folder. Set `vg.target` to `native` to check for CPU-only compatibility. The default `vulkan` check does not require a GPU.

For cross-language navigation in your own code, set an explicit entry. List files implementing `extern cpu` in `vg.native` and C++ callers of module exports in `vg.hosts`. **Go to Definition** on the C implementation or a recognized module call takes you back to VG. **Find All References** includes recognized host calls. Keep your C/C++ extension for general C/C++ editing.

See [Editor support](https://github.com/kaiyao-ge/vg-api/blob/main/docs/editor.md) · [编辑器支持](https://github.com/kaiyao-ge/vg-api/blob/main/docs/editor.zh-CN.md) for settings examples and troubleshooting.
