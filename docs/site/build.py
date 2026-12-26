"""Write the documentation as pages with a search field into build/docs. The argument is the path of Doxygen."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import unquote

import process

HERE = Path(__file__).resolve().parents[2]
SITE = HERE / "build/docs"
REPOSITORY = "https://github.com/Kaiyao-Ge/vg-api/blob/main/"


def with_versions(text):
    """The page about compilation with both versions of each program in place of the diff."""
    made = process.interactive()
    kinds = iter(re.findall(r"(?m)^```(\w+)\n", process.PAGE.read_text(encoding="utf8")))
    text = re.sub(r'(?s)<div class="fragment">.*?</div><!-- fragment -->',
                  lambda block: next(made) if next(kinds) == "diff" else block[0], text)
    text = re.sub(r'在<a href="[^"]*">网页版</a>中可以', "下面可以", text)
    script = (HERE / "docs/site/process.js").read_text(encoding="utf8")
    return text.replace("</body>", f"<script>\n{script}</script>\n</body>")


def broken_links():
    texts = {page.name: page.read_text(encoding="utf8") for page in SITE.glob("*.html")}
    places = {name: {"", *re.findall(r'(?:id|name)="([^"]+)"', text)} for name, text in texts.items()}
    broken = []
    for name, text in texts.items():
        for link in re.findall(r'(?:href|src)="([^"]+)"', text):
            file, _, place = unquote(link).partition("#")
            known = place in places[file or name] if (file or name) in places else (SITE / file).exists()
            if not known and not re.match(r"\w+:", link):
                broken.append(f"{name}: {link}")
    return broken


def main():
    shutil.rmtree(SITE, ignore_errors=True)
    SITE.mkdir(parents=True)
    subprocess.run([sys.argv[1], "docs/site/Doxyfile"], cwd=HERE, check=True)
    # Doxygen leaves links to a place in another page, to programs and to pictures as they are in the Markdown files.
    pages, texts = {HERE / "docs/index.md": "index.html"}, {}
    for page in SITE.glob("*.html"):
        texts[page.name] = text = page.read_text(encoding="utf8")
        if program := re.search(r"<title>VG: (\S+\.vg)", text):
            pages[HERE / program[1]] = page.name
    for source in re.findall(r"\S+\.md", (HERE / "docs/site/Doxyfile").read_text(encoding="utf8")):
        # The name of a page is the path, with an underscore before each capital letter.
        page = "md_" + re.sub("[A-Z]", lambda c: "_" + c[0].lower(), source[:-3]).replace("/", "_2") + ".html"
        pages.setdefault(HERE / source, page)
    for source, page in pages.items():
        if source.suffix != ".md":
            continue

        def link(match):
            target, _, place = unquote(match[1]).partition("#")
            if ":" in target or (SITE / (target or page)).exists():
                return match[0]
            target = (source.parent / target).resolve()
            if target not in pages:  # The target is not one of these pages, so link to the repository.
                return f'<a href="{REPOSITORY}{target.relative_to(HERE).as_posix()}">{match[2]}</a>'
            return f'<a href="{pages[target]}{"#" * bool(place)}{place}">{match[2]}</a>'

        def picture(match):
            file = (source.parent / match[1]).resolve()
            shutil.copy(file, SITE)
            return f'<img src="{file.name}"'

        text = re.sub(r'<a (?:class="el" )?href="([^"]*)">(.*?)</a>', link, texts[page])
        text = re.sub(r'<img src="(\.\.?/[^"]*)"', picture, text)
        if source == process.PAGE:
            text = with_versions(text)
        (SITE / page).write_text(text, encoding="utf8", newline="\n")
    if broken := broken_links():
        sys.exit("Links without a target:\n" + "\n".join(broken))
    print(SITE / "index.html")


if __name__ == "__main__":
    main()
