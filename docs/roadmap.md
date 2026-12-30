# Roadmap

[中文](roadmap.zh-CN.md)

These are questions for future work. They have no release dates or commitments. For what you can use today, see [platform support](support.md) and the [release notes](releases.md).

## Open questions

| Area | What to investigate |
|---|---|
| Parallel loops | Which additional array access patterns can run in place while preserving [snapshot semantics](model.md) and reporting write conflicts? |
| Repeated work | After several edits in [Tidal Ruins](process.md#reusing-the-face-list-in-tidal-ruins), when is it cheaper to track the affected cells than to recompute the whole grid? |
| Performance across devices | How well do the [matrix layout and CPU scheduling decisions](performance.md) hold up on other processors and input sizes? |
| Diagnostics | Can a [dispatch plan](cli.md#explain) make it easier to find the source operation responsible for a wait or a temporary array? |
| Distribution | What does it take to run a signed build of the [macOS preview](install.md#macos) on another Mac? |

## Contributing an example

If one of these limits affects your work, [open an issue](https://github.com/Kaiyao-Ge/vg-api/issues) with a small program and the result you need. For performance questions, include the device, input size and [measurements](performance.md#measuring). See [development and testing](contributing.md) to try a change locally.
