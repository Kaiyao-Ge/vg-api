"""Check the links as deployed, including the project prefix and generated section IDs."""
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit


class Page(HTMLParser):
    def __init__(self, file):
        super().__init__()
        self.ids = {""}
        self.urls = []
        self.feed(file.read_text(encoding="utf8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.ids.add(value)
            elif key in ("href", "src", "poster") and value:
                self.urls.append(value)


def check(root):
    pages = {"/" + file.relative_to(root).as_posix(): Page(file) for file in root.joinpath("vg-api").rglob("*.html")}
    broken = set()
    for path, page in pages.items():
        for link in page.urls:
            url = urlsplit(urljoin(path, link))
            if url.scheme or url.netloc:
                continue
            dest = unquote(url.path)
            if dest + "/index.html" in pages:
                dest += "/"
            if dest.endswith("/"):
                dest += "index.html"
            if dest in pages:
                if unquote(url.fragment) in pages[dest].ids:
                    continue
            elif dest.startswith("/vg-api/") and (root / dest[1:]).is_file():
                continue
            broken.add(f"{path}: {link}")
    if broken:
        raise ValueError("Broken links in the published site:\n" + "\n".join(sorted(broken)))
    print(f"Checked {sum(len(p.urls) for p in pages.values())} links in {len(pages)} pages.")
