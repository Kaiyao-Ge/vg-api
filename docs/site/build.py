"""Write the documentation as pages with a search field into build/docs, with the Chinese pages in build/docs/zh-CN.
The argument is the path of Doxygen."""
import json
from os.path import relpath
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import unquote

import process

HERE = Path(__file__).resolve().parents[2]
SITE = HERE / "build/docs"
SOURCE = "build/docs-source"
REPOSITORY = "https://github.com/Kaiyao-Ge/vg-api/blob/main/"
SETTINGS = (HERE / "docs/site/Doxyfile").read_text(encoding="utf8")
SUBPAGES = {
    "examples/README.md": ("examples/compute/gpt/README.md", "examples/graphics/tide/README.md",
                           "examples/simulation/fluid/README.md"),
    "docs/performance.md": ("tests/bench/README.md", "tests/ports/README.md"),
    "tests/bench/README.md": ("tests/bench/results.md", "tests/bench/hand/README.md"),
    "tests/ports/README.md": ("tests/ports/gpt/README.md",),
}
# By the end of the file name: the folder, more settings, and what the page about compilation says instead of a link to
# itself.
LANGUAGES = {
    "": (SITE, "", (r'On the <a href="[^"]*">web page</a> you can', "Below you can")),
    ".zh-CN": (SITE / "zh-CN", 'HTML_OUTPUT = zh-CN\nOUTPUT_LANGUAGE = Chinese\nPROJECT_BRIEF = "计算与图形写在同一个程序里"\n',
               (r'在<a href="[^"]*">网页版</a>中可以', "下面可以"))}


def documents():
    """The page of each Markdown file. Both languages have the same names, which are the paths of the English files."""
    pages = {}
    for source in re.findall(r"\S+\.md", SETTINGS):
        # The name of a page is the path, with an underscore before each capital letter.
        page = "md_" + re.sub("[A-Z]", lambda c: "_" + c[0].lower(), source[:-3]).replace("/", "_2") + ".html"
        for language, (folder, _, _) in LANGUAGES.items():
            if (file := HERE / f"{source[:-3]}{language}.md").exists():
                pages[file] = folder / ("index.html" if source == "docs/index.md" else page)
    return pages


def page_text(source, language, pages):
    """Prepare a Markdown copy for Doxygen, leaving the packaged and GitHub versions untouched."""
    file = HERE / f"{source[:-3]}{language}.md"
    # Some guides link to GitHub because the package omits tests/. Keep those pages local on the website.
    root = relpath(HERE, file.parent).replace("\\", "/")
    text = file.read_text(encoding="utf8").replace("](" + REPOSITORY, f"]({root}/")
    # The first link to each child also defines its parent in Doxygen's navigation tree.
    for child in SUBPAGES.get(source, ()):
        path = HERE / f"{child[:-3]}{language}.md"
        target = relpath(path, file.parent).replace("\\", "/")
        link = rf'\[([^\]\n"]+)\]\({re.escape(target)}\)'
        text, found = re.subn(link, rf'@subpage {pages[path].stem} "\1"', text, count=1)
        if not found:
            raise ValueError(f"{file} needs a link to {target}")
    # Doxygen leaves links with fragments alone. Add an empty fragment for cross-language linking.
    text = re.sub(r"(\]\([^):#]+\.md)\)", r"\1#)", text)
    if language == ".zh-CN":
        # Doxygen misses emphasis next to Chinese characters and punctuation. Leave code alone.
        text = re.sub(r"```.*?```|`[^`\n]*`|\*\*([^*\n]+)\*\*",
                      lambda m: f"<strong>{m[1]}</strong>" if m[1] else m[0], text, flags=re.S)
    return text


def doxygen(language, pages):
    folder, settings, _ = LANGUAGES[language]
    settings = SETTINGS + settings
    for source in dict.fromkeys(re.findall(r"\S+\.md", SETTINGS)):
        file = HERE / f"{source[:-3]}{language}.md"
        if file in pages:
            copy = HERE / SOURCE / source
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(page_text(source, language, pages), encoding="utf8", newline="\n")
        settings = settings.replace(source, f"{SOURCE}/{source}" if file in pages else "")
    settings += f"STRIP_FROM_PATH = {SOURCE} .\n"
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.argv[1], "-"], input=settings, encoding="utf8", cwd=HERE, check=True)


def with_versions(text, language):
    """Replace the examples with the plans for both versions of each program."""
    made = process.interactive(language)
    kinds = iter(re.findall(r"(?m)^```(\w+)\n", process.page(language).read_text(encoding="utf8")))
    text = re.sub(r'(?s)<div class="fragment">.*?</div><!-- fragment -->',
                  lambda block: next(made) if next(kinds) in ("diff", "cpp") else block[0], text)
    text = re.sub(*LANGUAGES[language][2], text)
    script = (HERE / "docs/site/process.js").read_text(encoding="utf8")
    return text.replace("</body>", f"<script>\n{script}</script>\n</body>")


def site_file(path):
    """A relative link can reach a checkout file locally that is absent from GitHub Pages."""
    path = path.resolve()
    return path.is_relative_to(SITE) and path.is_file()


def search_scopes(folder, titles):
    """Doxygen 1.10 shows the parent page ID in the scope field of subpage search results."""
    for index in (folder / "search").glob("*_*.js"):
        text = index.read_text(encoding="utf8")
        updated = re.sub(r"(?<=,1,)'(md_\w+)'(?=\])",
                         lambda m: json.dumps(titles[m[1]], ensure_ascii=False), text)
        if updated != text:
            index.write_text(updated, encoding="utf8", newline="\n")


def broken_links():
    texts = {page: page.read_text(encoding="utf8") for page in SITE.rglob("*.html")}
    places = {page: {"", *re.findall(r'(?:id|name)="([^"]+)"', text)} for page, text in texts.items()}
    broken = []
    for page, text in texts.items():
        for link in re.findall(r'(?:href|src)="([^"]+)"', text):
            if re.match(r"\w+:", link):
                continue
            file, _, place = unquote(link).partition("#")
            target = (page.parent / file).resolve() if file else page
            known = place in places[target] if target in places else site_file(target)
            if not known:
                broken.append(f"{page.relative_to(SITE)}: {link}")
    return broken


def main():
    if SITE.exists():
        try:
            shutil.rmtree(SITE)
        except PermissionError:
            # Windows may leave the empty directory open during a local preview.
            if any(SITE.iterdir()):
                raise
    markdown = documents()
    for language, (folder, _, _) in LANGUAGES.items():
        doxygen(language, markdown)
        # Doxygen leaves links to a place in another page, to programs and to pictures as they are in the Markdown
        # files.
        pages = dict(markdown)
        home = "VG 文档首页" if language else "VG documentation home"
        titles = {}
        for page in folder.glob("*.html"):
            text = page.read_text(encoding="utf8")
            if page.stem.startswith("md_"):
                titles[page.stem] = re.search(r"<title>VG: (.*?)</title>", text)[1]
            if program := re.search(r"<title>VG: (\S+\.vg)", text):
                pages[HERE / program[1]] = page
            # The project title stays visible when the navigation tree is hidden on narrow screens.
            if '<div id="projectname">VG' in text:
                text = text.replace('<div id="projectname">VG',
                                    f'<div id="projectname"><a href="index.html" aria-label="{home}">VG</a>', 1)
                page.write_text(text, encoding="utf8", newline="\n")
        search_scopes(folder, titles)
        for source, page in markdown.items():
            if page.parent != folder:
                continue

            def link(match):
                target, _, place = unquote(match[1]).partition("#")
                if not target or ":" in target or site_file(folder / target):
                    return match[0]
                target = (source.parent / target).resolve()
                if target in pages:
                    address = relpath(pages[target], folder).replace("\\", "/")
                else:
                    address = REPOSITORY + target.relative_to(HERE).as_posix()
                return f'<a href="{address}{"#" * bool(place)}{place}">{match[2]}</a>'

            def picture(match):
                file = (source.parent / match[1]).resolve()
                shutil.copy(file, folder)
                return f'<img src="{file.name}"'

            text = re.sub(r'<a (?:class="el" )?href="([^"]*)">(.*?)</a>', link, page.read_text(encoding="utf8"))
            text = re.sub(r'<img src="(\.\.?/[^"]*)"', picture, text)
            if source == process.page(language):
                text = with_versions(text, language)
            page.write_text(text, encoding="utf8", newline="\n")
    if broken := broken_links():
        sys.exit("Links without a target:\n" + "\n".join(broken))
    print(SITE / "index.html")


if __name__ == "__main__":
    main()
