"""Print the Korean study handout from the same HTML that is published on Pages."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

SITE = Path(__file__).resolve().parent / "dist"
PUBLIC = "https://ahnsh03.github.io/2026-2-CURVE/paper/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Local PDF path outside the published site")
    parser.add_argument("--chrome", help="Path to an installed Chromium browser")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(SITE.resolve()):
        parser.error("Choose an output outside the public site directory")
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=SITE)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=args.chrome, args=["--disable-gpu", "--disable-background-networking"])
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{server.server_port}/results/independent/brief-ko.html")
            page.emulate_media(media="print")
            page.evaluate("document.fonts.ready")
            page.evaluate("""publicBase => {
                for (const link of document.links) {
                    const url = new URL(link.href);
                    if (url.origin === location.origin) {
                        link.href = publicBase + url.pathname.slice(1) + url.search + url.hash;
                    }
                }
            }""", PUBLIC)
            pdf = page.pdf(prefer_css_page_size=True, print_background=True, tagged=True)
            args.output.write_bytes(pdf)
            browser.close()


if __name__ == "__main__":
    main()
