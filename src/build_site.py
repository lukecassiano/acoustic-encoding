"""Build the CAMP website as plain static files: dist/site/, ready for any web host.

Same layout as src.serve_web: web/ at the root, the exported model (data/web/) under
data/. Only what the page loads is copied: text files, no raw binaries, audio or ratings.

Usage:
  python -m src.build_site
"""

import shutil

from .serve_web import DATA, ROOT, SKELETON, WEB

SITE = ROOT / "dist" / "site"
ABOUT = ("CAMP predicts how a listener's brain responds to music, from the audio alone. Play a built-in example or "
         "your own audio file and watch the predicted fMRI response on a 3D brain or on brain slices, for five "
         "listeners. Also simulates how sound reaches the two ears in a room, and reads out perceived emotion.")


def page():
    """web/index.html is a fragment (title, fonts, style, then the body): give it a real head."""
    head, body = (WEB / "index.html").read_text(encoding="utf-8").split("</style>", 1)
    skeleton = SKELETON.replace("</head><body>", "")
    head = head.replace("</title>", f'</title>\n<meta name="description" content="{ABOUT}">', 1)
    return f"{skeleton}\n{head}</style>\n</head><body>{body}\n</body></html>\n"


def main():
    if SITE.exists():  # emptied, not removed, so a server on this folder keeps working
        for f in SITE.iterdir():
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(page(), encoding="utf-8", newline="\n")
    (SITE / ".nojekyll").touch()  # GitHub Pages: serve the files as they are
    for f in WEB.glob("*.js"):
        shutil.copy(f, SITE / f.name)
    for f in DATA.rglob("*"):
        if f.name.endswith(".gz.b64.txt") or (f.suffix == ".json" and f.name != "check.json"):
            to = SITE / "data" / f.relative_to(DATA)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, to)
    files = [f for f in SITE.rglob("*") if f.is_file()]
    print(f"dist/site: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
