"""Refresh the standalone web reader from the published PDF. Requires PyMuPDF."""

from hashlib import sha256
from pathlib import Path
import re

import pymupdf


ROOT = Path(__file__).resolve().parent / "dist"
SOURCE = ROOT / "assets/curve-paper.pdf"
PAGES = SOURCE.parent / "paper"
READER = ROOT / "paper.html"


def main():
    digest = sha256(SOURCE.read_bytes()).hexdigest()[:10]
    PAGES.mkdir(exist_ok=True)
    images = []
    with pymupdf.open(SOURCE) as pdf:
        for i, page in enumerate(pdf, 1):
            # Outlined glyphs retain the embedded Korean fonts and math on phones.
            svg = page.get_svg_image(text_as_path=True)
            path = PAGES / f"page-{i}.svg"
            path.write_text(svg, encoding="utf-8")
            width, height = (round(x * 100) for x in (page.rect.width, page.rect.height))
            load = 'fetchpriority="high"' if i == 1 else 'loading="lazy"'
            images.append(
                f'      <img src="{path.relative_to(ROOT).as_posix()}?v={digest}" '
                f'width="{width}" height="{height}" {load} alt="CURVE 논문 {i}쪽">'
            )

    html = READER.read_text(encoding="utf-8")
    head, rest = html.split("<!-- pages -->")
    _, tail = rest.split("<!-- end pages -->")
    head, count = re.subn(r'assets/curve-paper\.pdf\?v=[0-9a-f]+', f'assets/curve-paper.pdf?v={digest}', head)
    assert count == 1 and images
    READER.write_text(head + "<!-- pages -->\n" + "\n".join(images) +
                      "\n      <!-- end pages -->" + tail, encoding="utf-8")


if __name__ == "__main__":
    main()
