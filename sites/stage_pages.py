"""Stage the two CURVE editions and their previous entry points for GitHub Pages."""

import argparse
import json
import os
import shutil
from html.parser import HTMLParser
from pathlib import Path
from string import Template


SITES = Path(__file__).resolve().parent
EDITIONS = {"paper": SITES / "curve/dist", "showcase": SITES / "lanes-in-focus/dist"}
REDIRECTS = (
    ("index.html", "showcase/", "CURVE"),
    ("curve/index.html", "showcase/", "CURVE"),
    ("team/index.html", "showcase/", "CURVE"),
    ("results/independent/brief-ko.html", "paper/results/independent/brief-ko.html", "CURVE Paper · 한국어 요약"),
)


class PageAnchors(HTMLParser):
    def __init__(self, edition):
        super().__init__()
        self.ids = set()
        self.feed((EDITIONS[edition] / "index.html").read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        self.ids.update(value for name, value in attrs if name == "id" and value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Pages checkout or local preview directory")
    destination = parser.parse_args().destination.resolve()
    for source in EDITIONS.values():
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            parser.error("Choose a destination separate from the site sources.")

    for edition, source in EDITIONS.items():
        shutil.copytree(source, destination / edition, dirs_exist_ok=True)

    template = Template((SITES / "redirect.html").read_text(encoding="utf-8"))
    # Keep bookmarked fragments that only exist in the previous default edition.
    paper_anchors = sorted(PageAnchors("paper").ids - PageAnchors("showcase").ids)
    for old_path, canonical_path, title in REDIRECTS:
        alias = destination / old_path
        alias.parent.mkdir(parents=True, exist_ok=True)
        relative_path = os.path.relpath(destination / canonical_path, alias.parent).replace(os.sep, "/")
        if canonical_path.endswith("/"):
            relative_path += "/"
        target_path = json.dumps(relative_path)
        if old_path == "index.html":
            target_path = f'{json.dumps(paper_anchors)}.includes(location.hash.slice(1)) ? "paper/" : {target_path}'
        alias.write_text(template.substitute(title=title, canonical_path=canonical_path, target_path=target_path,
                                             relative_path=relative_path), encoding="utf-8")


if __name__ == "__main__":
    main()
