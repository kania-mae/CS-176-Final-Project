# Evaluation dataset

Put your **15–20 real receipts** here (anonymise: crop or blur names, card numbers, phone numbers).

```
dataset/
├── images/          one photo per receipt: 01_jollibee_clear.jpg, 02_bir_crumpled.jpg, ...
└── ground_truth/    one JSON per image with the SAME file stem: 01_jollibee_clear.json
```

## Ground-truth format

```json
{
  "merchant": "Jollibee",
  "condition": "glare",
  "total": 382.00,
  "items": [
    {"name": "Chicken Lauriat", "qty": 1, "line_total": 189.00},
    {"name": "Coke Float",      "qty": 2, "line_total": 118.00},
    {"name": "Halo-Halo",       "qty": 1, "line_total": 75.00}
  ],
  "text": "full manual transcription of the receipt, one line per printed row"
}
```

- `condition` is one of `clear`, `glare`, `tilt`, `crumpled`, `dim` (or your own labels) and is used for the
  per-condition breakdown.
- `total` is the final amount due as printed. `line_total` is the printed amount for that row.
- `text` is optional but needed for CER/WER. Transcribe exactly what is printed.
- `samples/sample_receipt.json` is a working example.

## Capture protocol (suggested)

Photograph each receipt once per condition you want to study, from a normal phone distance. Aim for a mix:
about 4 clear, 4 tilted, 4 glare/shiny, 4 crumpled, and a few BIR thermal receipts with faded print.
For `SROIE` / `CORD` samples, convert their labels into the same JSON format and add them here.

## Run

```bash
python evaluate.py                       # uses the best available OCR engine
python evaluate.py --engine tesseract    # re-run with another engine to compare
```

Results are written to `outputs/` and appear on the app's **Evaluation** page.
