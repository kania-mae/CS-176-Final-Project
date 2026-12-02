"""Print an eval_summary.csv as the Markdown results table used in README.md.

    python scripts/results_table.py outputs/paddle_backup/eval_summary.csv
    python scripts/results_table.py outputs/tesseract_backup/eval_summary.csv

Best value per column is bold: lowest CER / WER, highest exact total, highest item precision and recall.
"""
import csv
import sys

NAMES = {"A": "A raw", "B": "B warped", "C": "C warped + illumination", "D": "D warped + binarised"}


def main(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ("cer", "wer", "exact_total_accuracy", "item_precision", "item_recall",
                    "flag_precision", "flag_recall", "avg_seconds"):
            r[key] = float(r[key])
        r["receipts"] = int(r["receipts"])

    best_cer = min(r["cer"] for r in rows)
    best_wer = min(r["wer"] for r in rows)
    best_total = max(r["exact_total_accuracy"] for r in rows)
    best_items = max((r["item_precision"], r["item_recall"]) for r in rows)

    def bold(text, is_best):
        return f"**{text}**" if is_best else text

    print("| Config | CER | WER | Exact total | Item P / R | Flag P / R | s/receipt |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        n = r["receipts"]
        correct = round(r["exact_total_accuracy"] * n)
        cells = [
            NAMES.get(r["config"], r["config"]),
            bold(f"{r['cer']:.3f}", r["cer"] == best_cer),
            bold(f"{r['wer']:.3f}", r["wer"] == best_wer),
            bold(f"{correct}/{n} ({r['exact_total_accuracy']:.2f})", r["exact_total_accuracy"] == best_total),
            bold(f"{r['item_precision']:.2f} / {r['item_recall']:.2f}",
                 (r["item_precision"], r["item_recall"]) == best_items),
            f"{r['flag_precision']:.2f} / {r['flag_recall']:.2f}",
            f"{r['avg_seconds']:.1f}",
        ]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/results_table.py <path to eval_summary.csv>")
    main(sys.argv[1])
