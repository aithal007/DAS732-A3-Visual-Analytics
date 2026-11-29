"""Regenerate the workflow diagrams and compile every TikZ diagram (report/diagrams/*.tex) to vector PDF
for the report and to 300-dpi PNG in images/ for the deck and the app.  Needs pdflatex and pdftoppm.

Size control: the diagrams embed figure thumbnails from report/diagrams/thumbs/ (1000 px, 256-colour
palette), and the report reads palette-optimised copies of the figures from report/figs/, so the report
PDF stays small enough for a submission portal. images/ keeps the full-resolution originals.
    python src/build_diagrams.py
"""
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIAG = ROOT / "report" / "diagrams"
THUMBS = DIAG / "thumbs"
FIGS = ROOT / "report" / "figs"


def shrink(src: Path, dst: Path, width: int):
    im = Image.open(src).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(dst, optimize=True)


THUMBS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)
for png in sorted((ROOT / "images").glob("*.png")):
    if not png.stem.startswith(("V0_", "W1_", "W2_", "W3_")):
        shrink(png, THUMBS / png.name, 1000)
        shrink(png, FIGS / png.name, 2600)

subprocess.run([sys.executable, str(ROOT / "src" / "build_workflow_diagrams.py")], check=True)
for tex in sorted(DIAG.glob("*.tex")):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=DIAG, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", tex.with_suffix(".pdf").name,
                    str(ROOT / "images" / tex.stem)], cwd=DIAG, check=True)
    for ext in (".aux", ".log"):
        tex.with_suffix(ext).unlink(missing_ok=True)
    print("built", tex.stem)
