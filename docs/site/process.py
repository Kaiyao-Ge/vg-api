"""The examples of docs/process.md: each diff block changes a program. Shows both versions with the compiler's plan."""
from html import escape
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parents[2]
PAGE = HERE / "docs/process.md"
VG = HERE / "build/vg" / ("vg.exe" if (HERE / "build/vg/vg.exe").exists() else "vg")
KERNEL = re.compile(r"kernel=\d+ (\w+) (\w*) (?:(\S+?):(\d+):\d+(?: in \w+\(\))?|\w+) ?(.*)")
CHECKED = "运行时检查下标"
TITLES = {"compact": "筛选", "scan": "扫描", "sum": "求和", "max": "最大值", "scalar": "更新标量"}


def examples():
    """The name, the program and the two versions of each example, each with the lines that the page shows."""
    for section in PAGE.read_text(encoding="utf8").split("\n## ")[1:]:
        if not (block := re.search(r"```diff\n(.*?)```", section, re.S)):
            continue
        program = (PAGE.parent / re.search(r"\((\S+\.vg)\)", section)[1]).resolve()
        source = program.read_text(encoding="utf8")
        names = [cell.strip() for cell in re.search(r"^\|(.*)\|$", section, re.M)[1].split("|")[1:]]
        versions = [change(source, block[1], sign) for sign in "-+"]
        yield section.split("\n")[0], program, block[0], list(zip(names, versions))


def change(source, diff, sign):
    """The program with the lines of one side of the diff, and the (number, changed, text) of these lines."""
    shown = []
    for hunk in diff.split("@@\n"):
        lines = hunk.splitlines()
        old, new = ("".join(line[1:] + "\n" for line in lines if line[:1] in keep) for keep in (" -", " " + sign))
        assert source.count(old) == 1, f"The program does not have these lines once:\n{old}"
        at = source[:source.index(old)].count("\n") + 1
        source = source.replace(old, new)
        kept = [line for line in lines if line[:1] in " " + sign]
        shown.append([(at + k, line[0] == sign, line[1:]) for k, line in enumerate(kept)])
    return source, shown


def compiled(program, source):
    """What the compiler prints about the program, the rows of its plan, and the places of its draws in order."""
    with tempfile.TemporaryDirectory(dir=HERE / "build") as folder:
        file, out = Path(folder, program.name), Path(folder, "out")
        # Imports are relative to the program.
        file.write_text(re.sub(r'(?m)^import "', f'import "{program.parent.as_posix()}/', source), encoding="utf8")
        run = subprocess.run([VG, "build", file, "--dump-plan", "--out", out], check=True, capture_output=True,
                             encoding="utf8")
        subprocess.run([VG, "emit", file, "--out", Path(folder, "raw")], check=True)
        subprocess.run([VG, "emit", file, "--after", "plan", "--out", Path(folder, "text")], check=True)
        plan = Path(folder, "raw/plan.txt").read_text(encoding="utf8")
        nodes = Path(folder, "text/plan.ir").read_text(encoding="utf8")
    sites = {n: (name, line) for n, name, line in re.findall(r'(?m)^@(\d+) "([^"]*)" (\d+)', nodes)}
    draws = dict.fromkeys(sites[n] for n in re.findall(r'(?m)^%\d+ "coverage" .* @(\d+)$', nodes))
    return "\n".join(run.stdout.splitlines()[:-1]), re.findall(r"(?m)^batch (\d+) \S+(.*)$", plan), iter(draws)


def names(items):
    return "、".join(dict.fromkeys(items))


def steps(text, batches, draws):
    """One entry for each loop, draw and render pass of the source: the place, the title and the notes."""
    result = []
    for part, (count, images) in zip(re.split(r"\n(?=kernel=)", text), batches, strict=True):
        kind, detail, file, line, uses = KERNEL.match(part).groups()
        uses = [use.split(":") for use in uses.split()]
        own = [(name.removeprefix("vg_"), use) for name, use in uses
               if use != "size" and not re.match(r"vg[A-Z]|vg_ranks$", name)]
        reads = [name for name, use in own if "read" in use]
        checked = [CHECKED] * (["vgFault", "read_write"] in uses)
        if kind == "coverage":
            written = re.findall(r"rw:(\w+)", images)
            result.append(((file, line), "渲染通道", [f"写 {names(written)}", f"读 {names(reads)}", *checked], 0))
            result += [(next(draws), "绘制", [], 1) for _ in range(int(count))]
            continue
        copies = [name[7:] for name, _ in uses if name.startswith("vgNext_")]
        if "no bounds checks if" in part:  # The variant without bounds checks of a loop listed above.
            notes = next(step for step in result if step[0] == (file, line))[2]
            notes[notes.index(CHECKED)] = "启动前比较长度，足够时跳过逐项检查"
        elif line and (not result or result[-1][0] != (file, line)):
            writes = [name for name, use in own if "write" in use] + copies
            result.append(((file, line), TITLES.get(detail, "循环"), [f"读 {names(reads)}"] * bool(reads) +
                           [f"写 {names(writes)}"] * bool(writes) + checked +
                           [f"{name} 的新值写入另一份存储" for name in copies], 1))
        else:  # A further launch of a collective operation. The last one that writes a variable writes the result.
            place, title, notes, launches = result.pop()
            writes = [name for name, use in own if "write" in use]
            notes = [note for note in notes if not (writes and note.startswith("写 "))]
            title = TITLES["compact"] if detail == "compact" else title
            result.append((place, title, notes + [f"写 {names(writes)}"] * bool(writes), launches + 1))
    return result


def version(program, source, shown):
    text, batches, draws = compiled(program, source)
    code = '<span class="gap">⋯</span>'.join("".join(
        f'<span class="row{" changed" * changed}" data-line="{n}"><i>{n}</i>{escape(line)}\n</span>'
        for n, changed, line in hunk) for hunk in shown)
    lines = {(program.name, str(n)) for hunk in shown for n, _, _ in hunk}
    rows, hidden = "", 0
    for place, title, notes, launches in steps(text, batches, draws):
        if place not in lines:
            hidden += launches > 0
        elif not launches:
            rows += f'<li class="pass"><b>{title}</b>：{escape("，".join(notes))}</li>'
        else:
            notes += [f"{launches} 次派发"] * (launches > 1)
            rows += (f'<li tabindex="0" data-line="{place[1]}"><b>{title}</b>，第 {place[1]} 行'
                     + "".join(f"<br>{escape(note)}" for note in notes) + "</li>")
    rows += f'<li class="pass">源码的其余部分还有 {hidden} 步，其中一些只在开始时执行</li>' * bool(hidden)
    return (f'<div class="columns"><pre class="source">{code}</pre><ol>{rows}</ol></div>'
            f"<details><summary>编译器的原始输出</summary><pre>{escape(text)}</pre></details>")


def interactive():
    """The HTML for each diff block, in the order of the page."""
    for name, program, _, versions in examples():
        buttons = "".join(f'<button aria-pressed="{str(not k).lower()}">{escape(label.replace("`", ""))}</button>'
                          for k, (label, _) in enumerate(versions))
        yield f'<div class="process"><div class="switch">{buttons}</div>' + "".join(
            f'<div class="version"{" hidden" * bool(k)}>{version(program, *made)}</div>'
            for k, (_, made) in enumerate(versions)) + "</div>"
