"""Build the Pages site from the same Markdown shipped with VG. Generated files stay under build/."""
import argparse
from html import escape
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import unquote

import links
import process

SOURCE = Path(__file__).resolve().parent
HERE = SOURCE.parents[1]
WORK = HERE / "build/site"
REPOSITORY = "https://github.com/Kaiyao-Ge/vg-api/blob/main/"
GITHUB = REPOSITORY.removesuffix("/blob/main/")
LANGUAGES = ("", ".zh-CN")
RELEASE = (SOURCE / "release.txt").read_text().splitlines()[0]
# A name without a directory is a guide in docs/. List each page once, in reading order.
SECTIONS = (
    ("Get started", "入门", ("index", "install", "editor", "tutorial")),
    ("Programming", "编程指南", ("model", "compute", "graphics", "interop")),
    ("Examples", "示例", ("examples/README", "examples/compute/gpt/README", "examples/simulation/fluid/README",
                        "examples/graphics/tide/README")),
    ("Reference", "参考手册", ("spec", "library", "cli", "errors", "support")),
    ("Inside VG", "深入理解 VG", ("process", "performance", "internals")),
    ("Benchmarks", "性能实验", ("tests/bench/README", "tests/bench/results", "tests/bench/hand/README",
                               "tests/ports/README", "tests/ports/gpt/README")),
    ("Project", "项目", ("contributing", "releases", "roadmap")),
)


def route(name):
    return "" if name == "index" else name.removesuffix("/README")


def documents():
    pages = {}
    for _, _, names in SECTIONS:
        for name in names:
            src = name if "/" in name else "docs/" + name
            for language in LANGUAGES:
                pages[HERE / (src + language + ".md")] = (("zh/" if language else "") + route(name)).rstrip("/")
    return pages


def page_text(source, pages, base):
    """Resolve links before Astro sees the staged copy. Code fences stay verbatim."""
    language = ".zh-CN" if source.name.endswith(".zh-CN.md") else ""
    title, text = source.read_text(encoding="utf8").split("\n", 1)
    header = {"title": title.removeprefix("# ")}
    if pages[source] in ("examples", "zh/examples"):
        header["sidebar"] = {"label": "示例总览" if language else "Overview"}
    if source.name.startswith("interop."):
        header["sidebar"] = {"label": "与 C 和 C++ 互操作" if language else "C and C++ interop"}
    if pages[source].split("/")[-1] in ("cli", "process"):
        script = pages[source].split("/")[-1] + ".js"
        header["head"] = [{"tag": "script", "attrs": {"type": "module", "src": base + "/" + script}}]
    text = re.sub(r"(?m)^\[(?:简体中文|中文|English)\]\([^)]+\)(?: · .*)?$", "", text, count=1)

    def link(m):
        prefix, path, fragment = m.groups()
        if path.startswith(REPOSITORY):
            target = HERE / unquote(path.removeprefix(REPOSITORY))
        elif ":" in path or path.startswith("/") or not path:
            return m[0]
        else:
            target = (source.parent / unquote(path)).resolve()
        relative = target.relative_to(HERE).as_posix()
        if target in pages:
            url = (base + "/" + pages[target]).rstrip("/") + "/"
        elif relative.startswith("assets/") and target.suffix in (".png", ".jpg", ".svg"):
            copied = WORK / "public" / relative
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, copied)
            url = base + "/" + relative
        else:
            kind = "tree" if target.is_dir() else "blob"
            ref = "main" if base.endswith("/dev") else os.environ.get("VG_DOCS_REVISION", "main")
            url = f"{GITHUB}/{kind}/{ref}/{relative}"
        return prefix + url + fragment

    parts = re.split(r"(?ms)(^```.*?^```$)", text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r'(\]\(|<img src=")([^#)"\s]*)([^)"\s]*)', link, parts[i])
    text = "".join(parts)
    if source.name.startswith("cli."):
        # A flag's definition should rank above its appearances in example commands.
        text = re.sub(r"(?m)^\| (`--[^`]+`)", r'| <span data-pagefind-weight="10">\1</span>', text)
    if source == process.page(language):
        header["tableOfContents"] = False
        examples = iter(process.interactive(language))
        # A single HTML block keeps Markdown from parsing either the code or the plan as prose.
        text = re.sub(r"(?ms)^```(?:cpp|diff)\n.*?^```$", lambda _: next(examples).replace("\n", "&#10;"), text)
        text = re.sub(r"On the \[web page\]\([^)]+\) you can", "You can", text)
        text = re.sub(r"在\[网页版\]\([^)]+\)中可以", "可以", text)
    if source.name.startswith("index."):
        label = "观看 VG 演示 · 44 秒" if language else "Watch VG in action · 44 s"
        media = (f'<details class="demo"><summary>{label}</summary>'
                 f'<video controls playsinline preload="none" poster="{base}/assets/tide.png" '
                 f'aria-label="{label}" src="{base}/vg.mp4"></video></details>')
        intro, rest = text.strip().split("\n\n", 1)
        text = f"{intro}\n\n{media}\n\n{rest}"
    return "---\n" + "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in header.items()) + "\n---\n" + text


def stage(base):
    """One generated content collection. No generated Markdown or node_modules under docs/."""
    pages = documents()
    if len(set(pages.values())) != len(pages):
        raise ValueError("Duplicate documentation route")
    for name in ("src", "public"):
        dest = WORK / name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(SOURCE / name, dest)
    for script in SOURCE.glob("*.js"):
        shutil.copyfile(script, WORK / "public" / script.name)
    for name in ("astro.config.mjs", "style.css", "package.json", "package-lock.json", "check.mjs"):
        shutil.copyfile(SOURCE / name, WORK / name)
    for source, slug in pages.items():
        page = WORK / "src/content/docs" / ((slug or "index") + ("/index" if slug == "zh" else "") + ".md")
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(page_text(source, pages, base), encoding="utf8")
    sidebar = [{"label": en, "translations": {"zh-CN": zh}, "items": [route(n) or "index" for n in names],
                "collapsed": en == "Benchmarks"} for en, zh, names in SECTIONS]
    config = {"sidebar": sidebar, "base": base, "release": RELEASE}
    (WORK / "site.json").write_text(json.dumps(config), encoding="utf8")


def legacy(site):
    """Old Doxygen URLs used in READMEs and bookmarks, including the original source line numbers."""
    files = json.loads((SOURCE / "legacy-files.json").read_text())
    # Older guides exposed diagrams alongside each language's HTML.
    for picture in (site / "assets").glob("*.png"):
        if not picture.name.startswith("tutorial-"):
            for location in (site, site / "zh-CN"):
                location.mkdir(exist_ok=True)
                shutil.copyfile(picture, location / picture.name)
    for source, slug in documents().items():
        name = source.relative_to(HERE).as_posix().replace(".zh-CN.md", ".md")
        old = "md_" + re.sub("[A-Z]", lambda m: "_" + m[0].lower(), name[:-3]).replace("/", "_2") + ".html"
        if name != "docs/index.md":
            redirect(site / ("zh-CN" if slug.startswith("zh/") else "") / old, "/vg-api/" + slug + "/")
    for prefix, home in (("", "/vg-api/"), ("zh-CN/", "/vg-api/zh/")):
        if prefix:
            redirect(site / prefix / "index.html", home)
        for name in ("pages.html", "files.html", "doxygen_crawl.html"):
            redirect(site / prefix / name, home + ("examples/" if name == "files.html" else ""))
        for name, path in files.items():
            kind = "tree" if name.startswith("dir_") else "blob"
            redirect(site / prefix / name, f"https://github.com/Kaiyao-Ge/vg-api/{kind}/v0.3.0/{path}")


def redirect(page, target):
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(f'<!doctype html><meta charset="utf-8"><meta name="robots" content="noindex">'
                    f'<title>VG</title><a href="{escape(target)}">VG documentation</a>'
                    '<script>location.replace(document.links[0].href+location.hash.replace(/^#autotoc_md/,"#")'
                    '.replace(/%E3%80%80/gi,"").replace(/-1$/,"").replace(/^#l0*(\\d+)$/,"#L$1"))</script>',
                    encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="build the development edition under /vg-api/dev/")
    args = parser.parse_args()
    base = "/vg-api/dev" if args.dev else "/vg-api"
    stage(base)
    lock = WORK / "package-lock.json"
    cached = WORK / "node_modules/.vg-lock"
    if not cached.exists() or cached.read_bytes() != lock.read_bytes():
        subprocess.run([shutil.which("npm") or "npm", "ci", "--no-fund", "--no-audit"], cwd=WORK, check=True)
        shutil.copyfile(lock, cached)
    subprocess.run(["node", "node_modules/astro/bin/astro.mjs", "build"], cwd=WORK, check=True,
                   env=dict(os.environ, ASTRO_TELEMETRY_DISABLED="1"))
    site = HERE / ("build/docs" + base)
    if not args.dev:
        legacy(site)
    links.check(HERE / "build/docs")
    print(site)


if __name__ == "__main__":
    main()
