"""Compare the Vulkan plans for two versions of each example in docs/process.md."""
from functools import cache
from html import escape
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parents[2]
VG = HERE / "build/vg" / ("vg.exe" if os.name == "nt" else "vg")
WORDS = {
    "": {"compact": "Filter", "map": "Map", "sum": "Sum", "scalar": "Scalar update", "loop": "Loop",
         "pass": "Render pass", "draw": "Draw", "at": "{}, line {}", "names": ", ",
         "reads": "reads {}", "writes": "writes {}", "checked": "checks indices at run time",
         "compared": "can skip bounds checks after comparing lengths",
         "moved": "writes the new values of {} to separate storage", "launches": "{} planned dispatches",
         "output": "Show the plan for this excerpt (JSON)"},
    ".zh-CN": {"compact": "筛选", "map": "映射", "sum": "求和", "scalar": "更新标量", "loop": "循环",
               "pass": "渲染通道", "draw": "绘制", "at": "{}，第 {} 行", "names": "、",
               "reads": "读 {}", "writes": "写 {}", "checked": "运行时检查下标",
               "compared": "比较长度后可以跳过下标检查",
               "moved": "{} 的新值写入另一份存储", "launches": "计划派发 {} 次",
               "output": "查看这段代码的计划（JSON）"}}


def page(language):
    return HERE / f"docs/process{language}.md"


def examples(language=""):
    """Each section compares two versions of the first linked VG program."""
    for section in page(language).read_text(encoding="utf8").split("\n## ")[1:]:
        if not (block := re.search(r"```diff\n(.*?)```", section, re.S)):
            continue
        entry = (HERE / "docs" / re.search(r"\((\S+\.vg)\)", section)[1]).resolve()
        source = entry.read_text(encoding="utf8")
        labels = [cell.strip().replace("`", "") for cell in re.search(r"^\|(.*)\|$", section, re.M)[1].split("|")[1:]]
        yield entry, [(label, *change(source, block[1], sign)) for label, sign in zip(labels, "-+", strict=True)]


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


@cache
def compiled(entry, source):
    """Plan each version once for both languages. Keep temporary and checkout paths out of the site."""
    with tempfile.TemporaryDirectory(dir=HERE / "build") as folder:
        file = Path(folder, entry.name)
        # Resolve imports relative to the example, even for the temporary source file.
        file.write_text(re.sub(r'(?m)^import "', f'import "{entry.parent.as_posix()}/', source), encoding="utf8")
        run = subprocess.run([VG, "check", file, "--target", "vulkan", "--plan"],
                             stdout=subprocess.PIPE, encoding="utf8")
        if run.returncode:
            raise ValueError(run.stdout)

        def relative(site):
            if "path" in site:
                path = Path(site["path"])
                site["path"] = (entry if path == file else path).relative_to(HERE).as_posix()
            return site

        return json.loads(run.stdout, object_hook=relative)["entries"][0]["plan"]


def steps(batches, words, lines):
    """Combine the stages of a filter or reduction and show alternative batches only once."""
    alternatives = {b["fast"] for b in batches}
    groups = {}
    line = None
    for batch in batches:
        if batch["id"] in alternatives:
            continue
        if sites := [loop["site"] for loop in batch["loops"] if loop["site"]]:
            line = sites[0]["line"]
        # Intermediate scans and offsets have no site and belong to the preceding operation.
        if line is not None:
            groups.setdefault(line, []).append(batch)

    for line, group in groups.items():
        batch = group[0]
        arrays = [a for b in group for a in b["arrays"] if not re.match(r"vg[A-Z]|vg_ranks$", a["name"])]
        reads = [a["name"].removeprefix("vg_") for a in arrays if "read" in a["access"]]
        writes = [a["name"].removeprefix("vg_") for a in arrays if "write" in a["access"]]
        moved = [v["input"] for v in batch["versions"]]
        draws = batch["loops"][0]["op"] == "coverage"
        if draws:
            writes.extend(r["name"] for r in batch["resources"] if "write" in r["access"])
        notes = [words[key].format(words["names"].join(dict.fromkeys(names)))
                 for key, names in (("reads", reads), ("writes", writes + moved), ("moved", moved)) if names]
        if any(c["kind"] == "bounds" for c in batch["checks"]):
            notes.append(words["compared" if batch["fast"] is not None else "checked"])
        if draws:
            yield None, words["pass"], notes
            for draw in batch["loops"]:
                site = draw["site"]
                if site and (site["path"], site["line"]) in lines:
                    yield site["line"], words["draw"], []
        else:
            if len(group) > 1:
                notes.append(words["launches"].format(len(group)))
            name = group[-1]["loops"][0]["name"] or "loop"
            yield line, words[name], notes


def version(entry, source, shown, language=""):
    words = WORDS[language]
    code = '<span class="gap">⋯</span>'.join("".join(
        f'<span class="row{" changed" * changed}" data-line="{n}"><i>{n}</i>{escape(line)}\n</span>'
        for n, changed, line in hunk) for hunk in shown)
    path = entry.relative_to(HERE).as_posix()
    lines = {(path, n) for hunk in shown for n, _, _ in hunk}
    batches = []
    visible = False
    for batch in compiled(entry, source):
        if sites := [loop["site"] for loop in batch["loops"] if loop["site"]]:
            visible = any((site["path"], site["line"]) in lines for site in sites)
        if visible:
            batches.append(batch)
    rows = ""
    for line, title, notes in steps(batches, words, lines):
        label = f"<b>{title}</b>"
        if line:
            label = words["at"].format(label, line)
        attrs = f'tabindex="0" data-line="{line}"' if line else 'class="pass"'
        rows += f'<li {attrs}>' + "<br>".join([label, *map(escape, notes)]) + "</li>"
    output = escape(json.dumps(batches, ensure_ascii=False, indent=2))
    return (f'<div class="columns"><pre class="source">{code}</pre><ol>{rows}</ol></div>'
            f"<details><summary>{words['output']}</summary><pre>{output}</pre></details>")


def interactive(language):
    """The HTML for each comparison, in page order."""
    for entry, versions in examples(language):
        buttons = "".join(f'<button type="button" aria-pressed="{str(not k).lower()}">{escape(label)}</button>'
                          for k, (label, *_) in enumerate(versions))
        yield f'<div class="process"><div class="switch">{buttons}</div>' + "".join(
            f'<div class="version"{" hidden" * bool(k)}>{version(entry, *made, language)}</div>'
            for k, (_, *made) in enumerate(versions)) + "</div>"
