"""Stage the two CURVE editions and their previous entry points for GitHub Pages."""

import argparse
import os
import shutil
from pathlib import Path
from string import Template


SITES = Path(__file__).resolve().parent
EDITIONS = {"paper": SITES / "curve/dist", "showcase": SITES / "lanes-in-focus/dist"}
REDIRECTS = (
    ("index.html", "paper/", "CURVE Paper"),
    ("curve/index.html", "showcase/", "CURVE Showcase"),
    ("team/index.html", "showcase/", "CURVE Showcase"),
    ("results/independent/brief-ko.html", "paper/results/independent/brief-ko.html", "CURVE Paper · 한국어 요약"),
)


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
    for old_path, canonical_path, title in REDIRECTS:
        alias = destination / old_path
        alias.parent.mkdir(parents=True, exist_ok=True)
        relative_path = os.path.relpath(destination / canonical_path, alias.parent).replace(os.sep, "/")
        if canonical_path.endswith("/"):
            relative_path += "/"
        alias.write_text(template.substitute(title=title, canonical_path=canonical_path,
                                             relative_path=relative_path), encoding="utf-8")


if __name__ == "__main__":
    main()
