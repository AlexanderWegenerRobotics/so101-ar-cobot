"""Print sheet with the AprilTags of the cubes and bins at true size.

    python -m tools.print_tags                 logs/print_tags.pdf, US Letter, cube sizes from the scene
    python -m tools.print_tags --cube-mm 25.4 --out logs/print_tags_1in.pdf    stickers for 1 inch cubes
    python -m tools.print_tags --page a4

Reads sim/generated/scene_manifest.json (tag ids, colors, cube sizes) and config/scene.yaml (bin sticker size, face
fraction). A cube sticker covers the whole top face, a bin sticker is bins.tag_size wide. --cube-mm prints every cube
sticker for that cube edge instead; the detection only gets positions right once config/scene.yaml has the same size
(cubes.types.*.size, then python -m sim.scene_builder). Print at 100 % (no "fit to page") and check the 100 mm bar on
every page before cutting along the grey lines.
"""
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import yaml
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from sim.tags import tag_face_image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "sim" / "generated" / "scene_manifest.json"
CONFIG = ROOT / "config" / "scene.yaml"
OUT = ROOT / "logs" / "print_tags.pdf"
PAGES = {"letter": letter, "a4": A4}
MARGIN = 15 * mm
GAP = 12 * mm
LABEL = 4 * mm


def stickers(manifest, cfg, cube_size=None):
    """(label, tag id, sticker size in m, tag fraction of the sticker) for every bin and cube. A cube label has its
    color (its bin) and "heavy" for a cube the robot leaves to the human. cube_size (m) replaces the cube sizes."""
    out = [(b["name"], b["tag_id"], cfg["bins"]["tag_size"], 1.0) for b in manifest["bins"]]
    for c in manifest["cubes"]:
        label = f"{c['name']} {c['color']}" + (" heavy" if c["type"] == "heavy" else "")
        out.append((label, c["tag_id"], cube_size or c["size"], cfg["tags"]["face_fraction"]))
    return out


def scale_bar(pdf, page_h):
    y = page_h - MARGIN
    pdf.setLineWidth(1)
    pdf.line(MARGIN, y, MARGIN + 100 * mm, y)
    for x in (MARGIN, MARGIN + 100 * mm):
        pdf.line(x, y - 2 * mm, x, y + 2 * mm)
    pdf.setFont("Helvetica", 8)
    pdf.drawString(MARGIN + 103 * mm, y - 1 * mm, "this bar must measure 100 mm, print at 100 %")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--page", choices=PAGES, default="letter")
    parser.add_argument("--cube-mm", type=float,
                        help="cube edge in mm for every cube sticker (default: the sizes in the scene)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    cfg = yaml.safe_load(CONFIG.read_text())
    cube_size = args.cube_mm / 1000 if args.cube_mm else None
    page_w, page_h = PAGES[args.page]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(args.out, pagesize=(page_w, page_h))
    scale_bar(pdf, page_h)
    top = page_h - MARGIN - 10 * mm
    x, y, row_h = MARGIN, top, 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for label, tag_id, size, fraction in stickers(manifest, cfg, cube_size):
            side = size * 1000 * mm
            if x + side > page_w - MARGIN:
                x, y, row_h = MARGIN, y - row_h - LABEL - GAP, 0.0
            if y - side - LABEL < MARGIN:
                pdf.showPage()
                scale_bar(pdf, page_h)
                x, y, row_h = MARGIN, top, 0.0
            png = str(Path(tmp) / f"{tag_id}.png")
            face = tag_face_image(manifest["tag_family"], tag_id, fraction)
            cv2.imwrite(png, cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
            pdf.drawImage(png, x, y - side, side, side)
            pdf.setStrokeGray(0.6)
            pdf.setLineWidth(0.3)
            pdf.rect(x, y - side, side, side)
            pdf.setStrokeGray(0)
            pdf.setFont("Helvetica", 7)
            pdf.drawString(x, y - side - LABEL + 1 * mm, f"{label}  id {tag_id}  {size * 1000:.1f} mm")
            x, row_h = x + side + GAP, max(row_h, side)
    pdf.save()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
