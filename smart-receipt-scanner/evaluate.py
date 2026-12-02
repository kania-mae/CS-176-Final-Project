"""Run the preprocessing ablation (configs A-D) on a labelled receipt set.

    python evaluate.py                      # all receipts in dataset/, auto OCR engine
    python evaluate.py --engine tesseract   # compare engines by re-running with another engine
    python evaluate.py --dir samples        # try the synthetic sample

Layout: <dir>/images/<name>.jpg|png (or images next to the json in `samples/`) and
<dir>/ground_truth/<name>.json - see dataset/README.md for the JSON format.

Outputs (in outputs/): eval_results.csv (one row per receipt x config) and
eval_summary.csv (per-config averages), which the app's Evaluation page displays.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from modules.metrics import cer, match_items, precision_recall, wer
from modules.ocr_engine import run_ocr
from modules.preprocessing import CONFIGS, limit_size, preprocess_receipt
from modules.receipt_detection import detect_receipt_corners
from modules.receipt_parser import parse_receipt
from modules.reconciliation import reconcile

ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_pairs(directory: Path):
    """Yield (image path, ground-truth path) pairs."""
    image_dirs = [directory / "images", directory]
    truth_dirs = [directory / "ground_truth", directory]
    for image_dir in image_dirs:
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            for truth_dir in truth_dirs:
                for candidate in (truth_dir / f"{image.stem}.json", truth_dir / f"{image.stem.replace('_photo', '')}.json"):
                    if candidate.exists():
                        yield image, candidate
                        break
                else:
                    continue
                break


def evaluate_one(image_rgb, truth, config, corners, engine):
    processed, _ = preprocess_receipt(image_rgb, config, corners=corners, auto_detect=False)
    ocr = run_ocr(processed, engine)
    parsed = parse_receipt(ocr["lines"])
    items_sum = round(sum(i["Line Total"] for i in parsed["items"]), 2)
    check = reconcile(items_sum, parsed["receipt_total"], parsed["discount"], parsed["service_charge"])

    true_total = truth.get("total")
    true_items_sum = round(sum(i["line_total"] for i in truth.get("items", [])), 2)
    total_correct = true_total is not None and parsed["receipt_total"] is not None \
        and abs(parsed["receipt_total"] - float(true_total)) <= 0.01
    tp, fp, fn = match_items(parsed["items"], truth.get("items", []))
    numeric_error = (not total_correct) or abs(items_sum - true_items_sum) > 0.01
    hypothesis = "\n".join(r["row"] for r in parsed["rows"])
    return {
        "config": config, "engine": ocr["engine"], "seconds": round(ocr["seconds"], 2),
        "cer": cer(truth["text"], hypothesis) if truth.get("text") else np.nan,
        "wer": wer(truth["text"], hypothesis) if truth.get("text") else np.nan,
        "total_correct": int(total_correct), "item_tp": tp, "item_fp": fp, "item_fn": fn,
        "flagged": int(check["needs_review"]), "numeric_error": int(numeric_error),
    }


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for config, group in results.groupby("config"):
        tp, fp, fn = group["item_tp"].sum(), group["item_fp"].sum(), group["item_fn"].sum()
        item_p, item_r = precision_recall(tp, fp, fn)
        flag_tp = int(((group["flagged"] == 1) & (group["numeric_error"] == 1)).sum())
        flag_fp = int(((group["flagged"] == 1) & (group["numeric_error"] == 0)).sum())
        flag_fn = int(((group["flagged"] == 0) & (group["numeric_error"] == 1)).sum())
        flag_p, flag_r = precision_recall(flag_tp, flag_fp, flag_fn)
        rows.append({"config": config, "label": CONFIGS[config], "receipts": len(group),
                     "cer": group["cer"].mean(), "wer": group["wer"].mean(),
                     "exact_total_accuracy": group["total_correct"].mean(),
                     "item_precision": item_p, "item_recall": item_r,
                     "flag_precision": flag_p, "flag_recall": flag_r, "avg_seconds": group["seconds"].mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default=str(ROOT / "dataset"), help="folder with images/ and ground_truth/")
    parser.add_argument("--engine", default="auto", choices=["auto", "paddle", "easyocr", "tesseract"])
    parser.add_argument("--limit", type=int, default=0, help="only the first N receipts (quick test)")
    parser.add_argument("--out", default=str(ROOT / "outputs"))
    args = parser.parse_args()

    pairs = list(find_pairs(Path(args.dir)))
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise SystemExit(f"No image + ground-truth pairs found in {args.dir}. See dataset/README.md.")

    records = []
    for image_path, truth_path in pairs:
        truth = json.loads(truth_path.read_text())
        image = limit_size(np.array(ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")))
        corners, _ = detect_receipt_corners(image)  # detect once; configs B-D share the same corners
        for config in CONFIGS:
            record = {"receipt": image_path.name, "condition": truth.get("condition", "unspecified")}
            record.update(evaluate_one(image, truth, config, corners, args.engine))
            records.append(record)
            print(f"{image_path.name:30s} {config}  total_ok={record['total_correct']}  cer={record['cer']:.3f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    summary = summarise(results)
    results.to_csv(out / "eval_results.csv", index=False)
    summary.to_csv(out / "eval_summary.csv", index=False)
    by_condition = results.pivot_table(index="condition", columns="config", values="total_correct", aggfunc="mean")
    by_condition.to_csv(out / "eval_by_condition.csv")
    pd.set_option("display.width", 200)
    print("\n=== Summary by configuration ===\n", summary.drop(columns="label").round(3).to_string(index=False))
    print("\n=== Exact total accuracy by condition ===\n", by_condition.round(2).to_string())
    print(f"\nSaved CSVs to {out}")


if __name__ == "__main__":
    main()
