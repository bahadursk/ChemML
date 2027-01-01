"""Assemble one print-ready HTML file for the KDP paperback interior.

    python tools/make_print.py [--short-answers]

Reads the built website in book/_build/html, strips the site furniture from
every page and writes book/_build/html/print_interior.html, which
tools/print_pdf.js turns into the interior PDF. Nothing here touches the
website itself, and no PDF is ever written into the repository.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "book" / "_build" / "html"

DROP_CLASSES = ["d-print-none", "bd-header", "bd-sidebar-primary", "bd-sidebar-secondary",
                "bd-footer", "prev-next-area", "headerlink", "copybtn", "bd-toc",
                "sidebar-primary-items__start", "tocsection", "footer-article",
                "bd-header-article", "announcement"]


FRONT_MATTER = """
<section class="book-page title-page">
  <h1 class="big-title">Molecules into Models</h1>
  <p class="big-sub">Cheminformatics and Machine Learning for Molecular Discovery</p>
  <p class="big-author">Bahadur Sk</p>
</section>
<section class="book-page copyright-page">
  <p>Molecules into Models: Cheminformatics and Machine Learning for Molecular Discovery</p>
  <p>Copyright &copy; 2027 Bahadur Sk. All rights reserved.</p>
  <p>Text, code and figures in this book are original work by the author. The text is
  released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0)
  and the code under the MIT licence; see the book&rsquo;s repository for the full terms.</p>
  <p>Author: Dr. Bahadur Sk, ORCID 0000-0002-7098-5429,<br>
  Koneru Lakshmaiah Education Foundation (KL Deemed to be University),<br>
  Green Fields, Vaddeswaram, Guntur District, Andhra Pradesh 522302, India.</p>
  <p>Online edition, with runnable notebooks:
  https://bahadursk.github.io/ChemML/<br>
  Source code and data: https://github.com/bahadursk/ChemML</p>
  <p>First edition, 1 January 2027. Version 1.0.0.</p>
  <p>ISBN: &mdash;</p>
</section>
"""


def read_order(toc: Path) -> list[str]:
    spec = yaml.safe_load(toc.read_text())
    files = [spec["root"]]
    for part in spec.get("parts", []):
        for chapter in part.get("chapters", []):
            files.append(chapter["file"])
            for section in chapter.get("sections", []):
                files.append(section["file"])
    return files


def clean(article: BeautifulSoup, *, short_answers: bool) -> None:
    for selector in DROP_CLASSES:
        for tag in article.select(f".{selector}"):
            tag.decompose()
    for tag in article.select("a.headerlink, button, .cell_output .stderr, .toggle-button"):
        tag.decompose()
    # Code cells are shown in full; the website's "show/hide" wrappers are not printable.
    for details in article.find_all("details"):
        details.name = "div"
        for summary in details.find_all("summary"):
            summary.decompose()
    for div in article.select("div.plotly-graph-div"):
        note = BeautifulSoup(
            '<p class="interactive-note"><em>This figure is interactive in the online '
            'edition. Open the chapter at the book\'s website to rotate, zoom and hover '
            'over the points.</em></p>', "lxml").p
        div.replace_with(note)
    if short_answers:
        heading = article.find("h1")
        if heading is not None:
            note = BeautifulSoup(
                '<div class="admonition tip"><p class="admonition-title">About this '
                'appendix in the printed edition</p><p>Every answer below is complete: the '
                'reasoning, the numbers and what they mean. The runnable code for each '
                'answer is kept in the online edition, where you can execute and change it, '
                'at https://bahadursk.github.io/ChemML/ &mdash; printing it here would '
                'double the length of the book.</p></div>', "lxml").div
            heading.insert_after(note)
        for cell in article.select("div.cell"):
            cell.decompose()
        for block in article.select("div.highlight"):
            block.decompose()


def page_html(path: Path, *, short_answers: bool) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    article = soup.find("article", class_="bd-article")
    if article is None:
        return ""
    clean(article, short_answers=short_answers)
    # Cap every raster figure at the width that keeps it above 300 DPI in print.
    for img in article.find_all("img"):
        src = img.get("src", "")
        if src.startswith("http") or src.endswith(".svg"):
            continue
        target = (path.parent / src).resolve()
        if not target.exists():
            continue
        try:
            from PIL import Image
            with Image.open(target) as handle:
                px = handle.size[0]
        except Exception:
            continue
        inches = px / 300.0
        img["style"] = f"width:min(100%,{inches:.2f}in);height:auto;"

    inner = article.decode_contents()
    # the site's anchors are relative to the page's own folder
    folder = path.parent.relative_to(HTML).as_posix()
    if folder != ".":
        inner = re.sub(r'(src|href)="(?!https?:|#|/)', rf'\1="{folder}/', inner)
    return inner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--short-answers", action="store_true",
                        help="drop code cells from Appendix A1 to fit the page budget")
    args = parser.parse_args()

    order = read_order(ROOT / "book" / "_toc.yml")
    pieces = []
    for name in order:
        path = HTML / f"{name}.html"
        if not path.exists():
            print(f"missing {path}")
            continue
        short = args.short_answers and "A1_solutions" in name
        body = page_html(path, short_answers=short)
        pieces.append(f'<section class="book-page">\n{body}\n</section>')
        print(f"{'short ' if short else '      '}{name}")

    front = FRONT_MATTER
    style = (ROOT / "tools" / "print.css").read_text()
    document = (f"<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
                f"<title>Molecules into Models</title>\n<style>\n{style}\n</style>\n</head>\n"
                f"<body>\n" + front + "\n" + "\n".join(pieces) + "\n</body>\n</html>\n")
    out = HTML / "print_interior.html"
    out.write_text(document, encoding="utf-8")
    print(f"\nwrote {out} ({len(document) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
