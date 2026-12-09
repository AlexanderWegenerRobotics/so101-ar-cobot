"""Print sheet with the crosses of the gripper position test (`python -m controls.measure --tests position`).

    python -m tools.print_targets              logs/print_targets.pdf, US Letter

The crosses are TARGETS_MM of controls/measure.py. Print at 100 % (no "fit to page") and check the 100 mm bar. Tape
the sheet flat on the table with its "robot side" edge against the front of the arm's base, centered on the arm.
"""
import argparse
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from controls.measure import TARGETS_MM
from tools.print_tags import scale_bar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "print_targets.pdf"
CENTER_FROM_EDGE = 150 * mm   # from the robot side edge to the center cross
CROSS_SIZE = 8 * mm


def cross(pdf, x, y, label):
    half = CROSS_SIZE / 2
    pdf.line(x - half, y, x + half, y)
    pdf.line(x, y - half, x, y + half)
    pdf.drawString(x + 2 * mm, y + 2 * mm, label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    page_w, page_h = letter
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(args.out, pagesize=letter)
    scale_bar(pdf, page_h)
    pdf.setLineWidth(0.3)
    pdf.setFont("Helvetica", 8)
    for name, (away, left) in TARGETS_MM.items():
        cross(pdf, page_w / 2 - left * mm, CENTER_FROM_EDGE + away * mm, name)
    pdf.drawCentredString(page_w / 2, 6 * mm, "robot side: this edge against the front of the base, centered on the arm")
    pdf.save()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
