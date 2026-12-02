"""Generate a synthetic Philippine-style receipt photo (tilted, shadowed, on a dark table).

Used as a backup demo image and for pipeline smoke tests - NOT a substitute for the
15-20 real receipts in the evaluation. Run:  python scripts/make_sample_receipt.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                   "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Courier.ttc",
                   "C:/Windows/Fonts/consola.ttf"]

ITEMS = [(1, "CHICKEN LAURIAT", 189.00), (2, "COKE FLOAT", 118.00), (1, "HALO-HALO", 75.00)]
WIDTH_CHARS = 34


def load_font(size):
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def row(left, right):
    return left + " " * max(1, WIDTH_CHARS - len(left) - len(right)) + right


def receipt_lines():
    total = sum(p for _, _, p in ITEMS)
    vat = round(total / 1.12 * 0.12, 2)
    lines = ["SAMPLE CAFE", "123 Katipunan Ave, QC", "VAT REG TIN 000-000-000-000", "Date: 11/30/2026 12:45", "",
             "QTY ITEM                  AMOUNT"]
    lines += [row(f"{q} {name}", f"{price:,.2f}") for q, name, price in ITEMS]
    lines += ["", row("SUBTOTAL", f"{total:,.2f}"), row("TOTAL", f"{total:,.2f}"), row("CASH", "500.00"),
              row("CHANGE", f"{500 - total:,.2f}"), "", row("VATable Sales", f"{total - vat:,.2f}"),
              row("VAT Amount", f"{vat:,.2f}"), "", "THIS IS NOT AN OFFICIAL RECEIPT"]
    return lines, total


def flat_receipt(lines, size=30):
    font = load_font(size)
    line_h = int(size * 1.5)
    img = Image.new("RGB", (int(size * 0.62 * WIDTH_CHARS) + 80, line_h * (len(lines) + 2)), (250, 250, 247))
    draw = ImageDraw.Draw(img)
    for i, text in enumerate(lines):
        draw.text((40, line_h + i * line_h), text, fill=(25, 25, 25), font=font)
    return np.array(img)


def photograph(flat):
    """Place the receipt on a dark table with perspective tilt, uneven lighting and sensor noise."""
    rng = np.random.default_rng(7)
    h, w = flat.shape[:2]
    canvas_w, canvas_h = int(w * 1.7), int(h * 1.25)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dx, dy = canvas_w * 0.28, canvas_h * 0.08
    dst = np.float32([[dx + 30, dy + 25], [dx + w - 10, dy - 5], [dx + w + 20, dy + h - 30], [dx - 15, dy + h - 5]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    table = np.full((canvas_h, canvas_w, 3), (58, 52, 48), np.uint8)
    warped = cv2.warpPerspective(flat, matrix, (canvas_w, canvas_h), borderMode=cv2.BORDER_TRANSPARENT, dst=table)
    xs = np.linspace(0.62, 1.05, canvas_w, dtype=np.float32)[None, :, None]  # left-to-right shadow
    shaded = np.clip(warped.astype(np.float32) * xs, 0, 255)
    noisy = np.clip(shaded + rng.normal(0, 4, shaded.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(noisy, (3, 3), 0.6)


def main():
    lines, total = receipt_lines()
    flat = flat_receipt(lines)
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    Image.fromarray(flat).save(out / "sample_receipt_flat.png")
    Image.fromarray(photograph(flat)).save(out / "sample_receipt_photo.jpg", quality=90)
    truth = {"merchant": "Sample Cafe", "total": total, "condition": "tilt",
             "items": [{"name": n, "qty": q, "line_total": p} for q, n, p in ITEMS],
             "text": "\n".join(l for l in lines if l)}
    (out / "sample_receipt.json").write_text(json.dumps(truth, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
