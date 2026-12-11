"""Download the public sample documents and convert them to PDFs for testing.

Usage (from the project root):  python documents/make_sample_pdfs.py

Sources (public):
  * 37signals (Basecamp) Employee Handbook - https://github.com/basecamp/handbook
  * Apache License 2.0                     - https://www.apache.org/licenses/LICENSE-2.0
The generated PDFs are git-ignored: we commit the script, not third-party files.
"""
import re
import textwrap
import urllib.request
from pathlib import Path

import pymupdf

OUT = Path(__file__).parent
HB = "https://raw.githubusercontent.com/basecamp/handbook/master/"
HANDBOOK_PARTS = ["README", "getting-started", "benefits-and-perks", "how-we-work",
                  "our-rituals", "managing-work-devices", "moonlighting", "severance"]
APACHE = "https://raw.githubusercontent.com/apache/.github/main/LICENSE"


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8")


def clean_markdown(md: str) -> str:
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)          # images
    md = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", md)       # links -> text
    md = re.sub(r"[*_`]", "", md)                          # emphasis
    md = re.sub(r"^#+\s*", "", md, flags=re.M)             # headings
    return md.replace("’", "'").replace("“", '"').replace("”", '"')


def write_pdf(text: str, path: Path, title: str) -> None:
    lines = []
    for para in text.splitlines():
        lines.extend(textwrap.wrap(para, 95) or [""])
    doc = pymupdf.open()
    per_page = 58
    for start in range(0, len(lines), per_page):
        page = doc.new_page()                              # A4-ish default (595x842)
        y = 50
        for ln in lines[start:start + per_page]:
            page.insert_text((45, y), ln, fontsize=9.5, fontname="helv")
            y += 12.8
        page.insert_text((45, 820), f"{title} - page {page.number + 1}", fontsize=7)
    doc.set_metadata({"title": title})
    doc.save(path)
    print(f"wrote {path} ({doc.page_count} pages)")


if __name__ == "__main__":
    hb = "\n\n".join(clean_markdown(fetch(HB + p + ".md")) for p in HANDBOOK_PARTS)
    write_pdf(hb, OUT / "employee_handbook_37signals.pdf", "37signals Employee Handbook")
    write_pdf(fetch(APACHE), OUT / "apache_license_2.0.pdf", "Apache License 2.0")
