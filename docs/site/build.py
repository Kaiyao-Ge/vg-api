"""Write the documentation as pages with a search field into build/docs, with the Chinese pages in build/docs/zh-CN.
The argument is the path of Doxygen."""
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


def doxygen(language, pages):
    """Doxygen does not know the pages of the other language. It leaves a link to a place in a page as it is, so every
    link to a page gets an empty place."""
    folder, settings, _ = LANGUAGES[language]
    settings = SETTINGS + settings
    for source in dict.fromkeys(re.findall(r"\S+\.md", SETTINGS)):
        file = HERE / f"{source[:-3]}{language}.md"
        if file in pages:
            copy = HERE / SOURCE / source
            copy.parent.mkdir(parents=True, exist_ok=True)
            text = re.sub(r"(\]\([^):#]+\.md)\)", r"\1#)", file.read_text(encoding="utf8"))
            copy.write_text(text, encoding="utf8", newline="\n")
        settings = settings.replace(source, f"{SOURCE}/{source}" if file in pages else "")
    settings += f"STRIP_FROM_PATH = {SOURCE} .\n"
    folder.mkdir(parents=True)
    subprocess.run([sys.argv[1], "-"], input=settings, encoding="utf8", cwd=HERE, check=True)


def with_versions(text, language):
    """The page about compilation with both versions of each program in place of the diff."""
    made = process.interactive(language)
    kinds = iter(re.findall(r"(?m)^```(\w+)\n", process.page(language).read_text(encoding="utf8")))
    text = re.sub(r'(?s)<div class="fragment">.*?</div><!-- fragment -->',
                  lambda block: next(made) if next(kinds) == "diff" else block[0], text)
    text = re.sub(*LANGUAGES[language][2], text)
    script = (HERE / "docs/site/process.js").read_text(encoding="utf8")
    return text.replace("</body>", f"<script>\n{script}</script>\n</body>")


def broken_links():
    texts = {page: page.read_text(encoding="utf8") for page in SITE.rglob("*.html")}
    places = {page: {"", *re.findall(r'(?:id|name)="([^"]+)"', text)} for page, text in texts.items()}
    broken = []
    for page, text in texts.items():
        for link in re.findall(r'(?:href|src)="([^"]+)"', text):
            file, _, place = unquote(link).partition("#")
            target = (page.parent / file).resolve() if file else page
            known = place in places[target] if target in places else target.exists()
            if not known and not re.match(r"\w+:", link):
                broken.append(f"{page.relative_to(SITE)}: {link}")
    return broken


def main():
    shutil.rmtree(SITE, ignore_errors=True)
    markdown = documents()
    for language, (folder, _, _) in LANGUAGES.items():
        doxygen(language, markdown)
        # Doxygen leaves links to a place in another page, to programs and to pictures as they are in the Markdown
        # files.
        pages = dict(markdown)
        for page in folder.glob("*.html"):
            if program := re.search(r"<title>VG: (\S+\.vg)", page.read_text(encoding="utf8")):
                pages[HERE / program[1]] = page
        for source, page in markdown.items():
            if page.parent != folder:
                continue

            def link(match):
                target, _, place = unquote(match[1]).partition("#")
                if ":" in target or (folder / (target or page)).exists():
                    return match[0]
                target = (source.parent / target).resolve()
                if target not in pages:  # The target is not one of these pages, so link to the repository.
                    return f'<a href="{REPOSITORY}{target.relative_to(HERE).as_posix()}">{match[2]}</a>'
                address = relpath(pages[target], folder).replace("\\", "/")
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
