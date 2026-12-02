# Smart Receipt Scanner

**CS 176 Final Project · Group 6** — Bernadette Tan Bernardino · Anika Mae Padilla

A Streamlit app that turns a photo of a Philippine receipt into structured, editable expense data, checks that the
numbers add up, and splits the bill among friends. Unreliable fields are **flagged for review instead of silently
trusted**.

> OCR is imperfect. Always review the extracted data before paying anyone.

## Features

- **Input:** upload JPG/PNG, webcam, or a built-in sample receipt (honours phone EXIF rotation).
- **Preprocessing (OpenCV):** automatic receipt detection (Canny + contours), 4-point perspective correction,
  shadow/glare suppression, adaptive thresholding, and a manual-corner fallback.
- **OCR:** PaddleOCR (main) → EasyOCR (fallback) → Tesseract (baseline); automatic fallback if an engine is missing.
- **Layout-aware parser:** rows from box positions, quantity / unit price / line total, multi-line names, discounts,
  service charge, VAT lines, final-total priority rules, peso and O/0, S/5 clean-up, per-row review flags.
  Reads BIR VAT codes printed after prices (`398.00V`, `0.00VE`), treats Senior/PWD "Less 12% VAT" as a deduction
  (and "Add 12% VAT" as its reversal), and ignores the footer below the final total (payment, VAT breakdown, card slip).
- **Reconciliation:** items − discount + service charge vs. printed total, with a plain-language hint when it fails.
  For Senior/PWD receipts the discount includes the VAT deduction.
- **Bill splitting:** per-item sharing, proportional extras, exact-to-the-centavo shares, minimal "who pays whom".
- **History:** SQLite storage of reviewed receipts with spending summary.
- **Evaluation:** `evaluate.py` runs the four-configuration ablation and reports CER, WER, total accuracy,
  item precision/recall and reconciliation-flag precision/recall.

## Pipeline

```
photo ─► Canny edges + contours ─► 4 corners ─► perspective warp ─► illumination fix (or threshold)
      ─► OCR (text boxes + confidence) ─► group boxes into rows ─► classify rows (TOTAL / VAT / ITEM ...)
      ─► items, qty, prices ─► reconciliation ─► review & edit ─► save / split bill
```

| Config | Processing | Purpose |
|---|---|---|
| A | raw image | baseline |
| B | perspective-warped | effect of geometry correction |
| C | warped + background division + CLAHE | effect of lighting correction |
| D | warped + adaptive Gaussian threshold | binarisation alternative |

## Installation

**Use Python 3.10–3.12.** PaddlePaddle has no wheels for Python 3.13+, which causes
`Engine 'paddle_static' is unavailable because dependency 'paddlepaddle' is not installed`.

```bash
# macOS (Apple Silicon): install a supported Python once
brew install python@3.11

cd smart-receipt-scanner
/opt/homebrew/bin/python3.11 -m venv .venv      # Intel Mac: /usr/local/bin/python3.11
source .venv/bin/activate
python --version                                # must print 3.10.x - 3.12.x
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows: `py -3.11 -m venv .venv`, then `.venv\Scripts\activate`, then the same `pip` and `streamlit` commands.

**PaddlePaddle is pinned to 3.2.2.** Newer builds crashed on our machines with a oneDNN/PIR error
(`ConvertPirAttribute2RuntimeAttribute`); 3.2.2 is the version the results below were produced with.

The first OCR run downloads the PaddleOCR models (internet needed once). **Run one receipt before the demo** so the
models are cached and nothing downloads on stage.

Optional extras (fallback and baseline engines, tests): `python -m pip install -r requirements-dev.txt`
(Tesseract also needs the binary: `brew install tesseract` on macOS, or the UB-Mannheim installer on Windows; we used v5.5.5).

## Usage

1. Open **Scan Receipt**; upload a photo, use the webcam, or pick the built-in sample.
2. Check the outline overlay and the processed image. Wrong outline → enable *Adjust receipt corners manually*.
3. Press **Run OCR and extract receipt**. Boxes are coloured by confidence (red = review).
4. Fix flagged rows in the table; confirm discount, service charge and total. On Senior/PWD receipts the discount
   is the "Less 12% VAT" line plus the senior discount.
5. Read the reconciliation result, then **Save to history** or **Send to Split Bill**.
6. In **Split Bill**: list members, tick who had each item, choose the payer, read the settlement.
7. After running `evaluate.py`, open **Evaluation** to see the ablation charts.

## Model details

| Component | What it does |
|---|---|
| Canny + contours | Edge map of intensity changes; the largest convex, near-rectangular contour is the receipt |
| Perspective transform | Homography from the 4 detected corners to an upright rectangle |
| Background division + CLAHE | Estimates the paper background by morphological closing, divides it out, boosts local contrast |
| Adaptive threshold | Per-neighbourhood Gaussian threshold; robust to uneven lighting |
| PaddleOCR (main) | Pretrained, no training. Pipeline used: **PP-OCRv6_medium_det** (text detector) + **PP-OCRv6_medium_rec** (text recognizer), each with a confidence score |
| &nbsp;&nbsp;detector | DB-style segmentation detector. Backbone PPLCNetV4 (MetaFormer-style: 3x3 depthwise-conv token mixer + channel mixer), RepLKFPN neck (7x7 large-kernel reparameterised convs), auxiliary heads for deep supervision, DiceBCE loss |
| &nbsp;&nbsp;recognizer | CTC-based. Same PPLCNetV4 backbone with asymmetric stride (2,1) so height shrinks but width is kept, an EncoderWithLightSVTR neck (local conv + global self-attention), CTC head at inference (an NRTR head only supervises training) |
| EasyOCR (fallback) | CRAFT detector + CRNN recognizer (not run in our evaluation) |
| Tesseract v5.5.5 (baseline) | Classical LSTM-based engine, used as the non-deep-learning comparison |

Architecture details are from the [PP-OCRv6 documentation](https://www.paddleocr.ai/v3.7.0/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html).
Versions used: **paddleocr 3.7.0**, paddlex 3.7.2, paddlepaddle 3.2.2 (Python 3.12). With `lang="en"`, paddleocr 3.7.0
loads PP-OCRv6_medium_det and PP-OCRv6_medium_rec.

**No training was performed:** all OCR models are pretrained and used as published.

## Results (15 real receipts, 4 configurations)

Dataset: 15 phone photos (`IMG_7940`-`IMG_7955`): 12 flat, 2 tilted, 1 crumpled. Per-condition numbers for tilt and
crumpled therefore rest on 2 and 1 receipts and are anecdotal, not evidence. Three of the photos (`IMG_7942`,
`IMG_7945`, `IMG_7948`) are card-payment slips with no item lines, each for the same purchase as another photo in the
set (`IMG_7940`, `IMG_7946`, `IMG_7947`). The only crumpled photo (`IMG_7945`) is one of these slips.

### Parser on perfect text

To separate parsing errors from OCR errors, each receipt's hand-typed ground-truth `text` (one printed row per line)
was given straight to `parse_receipt` and scored with the same metrics as `evaluate.py`. No OCR is involved. The
fixes were developed on these same receipts, so the "after" row is not a held-out result.

| Parser | Exact total | Item P / R | Receipts reconciled |
|---|---|---|---|
| Before the fix | 10/15 | 0.66 / 0.83 | 0/15 |
| After the fix | **15/15** | **1.00 / 1.00** | **12/15** |

The fix: VAT codes glued to prices (`398.00V`) hid BIR item lines; "Sales Senior Citizen" was counted as a discount and
"Less 12% VAT" was not; "Total inc VAT" and "AMOUNT TO PAY" were not recognised as totals; footer lines below the total
(VAT breakdown, "TOTAL SC DISC", card balances) were read as items or discounts. The 3 receipts that still fail to
reconcile are the card slips, which have no items to add up.

### Full pipeline (OCR + parser)

**PaddleOCR (PP-OCRv6 medium)**

| Config | CER | WER | Exact total | Item P / R | Flag P / R | s/receipt |
|---|---|---|---|---|---|---|
| A raw | **0.134** | **0.183** | **14/15 (0.93)** | **0.59 / 0.58** | 0.57 / 1.00 | 22.0 |
| B warped | 0.171 | 0.221 | 10/15 (0.67) | 0.36 / 0.37 | 0.89 / 1.00 | 16.1 |
| C warped + illumination | 0.178 | 0.232 | 11/15 (0.73) | 0.37 / 0.37 | 0.78 / 1.00 | 15.7 |
| D warped + binarised | 0.220 | 0.355 | 8/15 (0.53) | 0.21 / 0.23 | 0.83 / 1.00 | 15.4 |

**Tesseract 5.5.5 (baseline)**

| Config | CER | WER | Exact total | Item P / R | Flag P / R | s/receipt |
|---|---|---|---|---|---|---|
| A raw | 0.489 | 0.941 | 6/15 (0.40) | 0.13 / 0.10 | 0.86 / 1.00 | 0.8 |
| B warped | **0.332** | **0.634** | **9/15 (0.60)** | **0.25 / 0.23** | 0.77 / 1.00 | 0.5 |
| C warped + illumination | 0.645 | 1.323 | 8/15 (0.53) | 0.06 / 0.07 | 0.83 / 1.00 | 0.7 |
| D warped + binarised | 0.757 | 1.573 | 6/15 (0.40) | 0.10 / 0.07 | 0.79 / 1.00 | 0.6 |

**Effect of the parser fix** (best configuration of each engine, before → after)

| Engine, config | Exact total | Item P / R |
|---|---|---|
| PaddleOCR, A raw | 9/15 → **14/15** | 0.35 / 0.45 → **0.59 / 0.58** |
| Tesseract, B warped | 7/15 → **9/15** | 0.15 / 0.18 → **0.25 / 0.23** |

Timings are wall-clock seconds on a laptop CPU and vary between runs and machines (PaddleOCR config A took 12.6 s per
receipt in the run before the fix and 22.0 s in this one).

**What the numbers say**

- **For PaddleOCR, the parser fix mattered more than any preprocessing.** It raised exact totals from 9/15 to 14/15 and
  item precision / recall from 0.35 / 0.45 to 0.59 / 0.58. The perfect-text test showed why: the old parser itself
  missed 5 totals and never reconciled a receipt.
- **Preprocessing did not help PaddleOCR.** Raw (A) was best on every accuracy metric: 14/15 exact totals against
  10/15 warped (B), 11/15 with illumination normalisation (C) and 8/15 binarised (D).
- **It did help Tesseract, mainly through geometry.** Warping (B) cut CER from 0.489 to 0.332 and raised exact totals
  from 6/15 to 9/15. Illumination normalisation and binarisation then pushed CER above raw (0.645 and 0.757), and
  neither beat warping alone.
- **PaddleOCR reads text far better than Tesseract** (best CER 0.134 vs 0.332, best exact total 14/15 vs 9/15), at
  15-22 s per receipt against under 1 s.
- Likely explanation (a hypothesis we did not isolate): PP-OCR models are trained with heavy augmentation and already
  cope with tilt and uneven lighting, so extra processing mostly removes grey-level detail and can crop content when
  the detected corners are wrong. Tesseract has no such robustness, so straightening the page helps it.
- **Item extraction is now limited by reading, not by the rules.** On perfect text the fixed parser finds every item
  on these 15 layouts, but with real OCR item recall is 0.58 at best: an item counts as missed when OCR changes its
  name below the 0.75 similarity threshold, misreads a digit in its price, or splits the row. One long receipt
  (`IMG_7944`) holds 27 of the 60 ground-truth items, so micro-averaged item metrics are dominated by it.
- **Reconciliation flags catch every error here but raise false alarms.** In every configuration of both engines,
  every receipt with a numeric error (wrong total, or item sum different from the true item sum) was flagged
  (recall 1.00). Precision is lower: in PaddleOCR config A, 57% of flagged receipts had a real error. The 3 card slips
  are always flagged, because they have no items to add up; whenever their total is read correctly they count as
  false alarms. With only 15 receipts, a recall of 1.00 is not a guarantee, so the check reduces, not removes, the
  need to review.

Reproduce: `python evaluate.py` and `python evaluate.py --engine tesseract` (back up `outputs/` between runs),
then print each table with `python scripts/results_table.py <folder>/eval_summary.csv`.
Raw CSVs: `outputs/paddle_backup/` and `outputs/tesseract_backup/`.

## Evaluation

Metrics (see `modules/metrics.py`):

- **CER / WER:** (substitutions + deletions + insertions) ÷ reference length, over characters / words.
- **Exact total accuracy:** share of receipts whose final total is read exactly right.
- **Item precision / recall:** an extracted item counts as correct if its name fuzzy-matches (similarity ≥ 0.75)
  **and** its price matches exactly.
- **Reconciliation flag precision / recall:** a receipt has a *numeric error* if the total is wrong or the item sum
  differs from the true item sum. Precision = flagged receipts that really had an error; recall = erroneous
  receipts that got flagged.

Dataset format and capture protocol: `dataset/README.md`. Run `python evaluate.py`.

## Project structure

```
app.py                      Streamlit UI (Scan, Split Bill, History, Evaluation, About)
evaluate.py                 ablation + metrics over dataset/
modules/
  receipt_detection.py      Canny/contours -> corners -> perspective warp
  preprocessing.py          configs A-D, illumination normalisation, adaptive threshold
  ocr_engine.py             PaddleOCR / EasyOCR / Tesseract behind one interface
  receipt_parser.py         rows, classification, items, totals, review flags
  reconciliation.py         total check with discounts / service charge / hints
  bill_splitter.py          centavo-exact splitting and settlement
  database.py               SQLite history
  metrics.py                CER, WER, item and flag metrics
scripts/make_sample_receipt.py   synthetic sample generator (backup demo)
scripts/results_table.py    eval_summary.csv -> README results table
samples/                    synthetic sample photo + ground truth
dataset/                    your real receipts + ground truth
docs/PRESENTATION.md        10-minute talk plan, demo checklist, Q&A prep
tests/                      pytest suite
```

Run the tests: `python -m pip install pytest && python -m pytest -q`

## Limitations

- Heavily crumpled, faded, or glare-covered thermal receipts still produce OCR errors; flags reduce, not remove, risk.
- Corner detection can fail when the background is similar in colour to the paper (manual corners exist for this).
- Parsing is rule-based and tuned for common Philippine receipt layouts; unusual layouts need review.
- The parser fixes were made by studying these same 15 receipts, so the perfect-text score (15/15) is not a held-out
  result. New layouts and keywords may still fail.
- Any "Less ... VAT" line above the total is treated as a deduction (the Senior/PWD VAT exemption). A receipt that
  prints it only as information, without an "Add ... VAT" line after it, will be flagged as a mismatch.
- A guessed quantity (plain leading/trailing number) can be wrong; such rows are flagged.
- OCR confidence is not field-level correctness, which is why reconciliation is a separate check.
- Evaluation set is small (15 receipts; 12 flat, 2 tilted, 1 crumpled), so condition-level claims are anecdotal.
- Warping can hurt when corner detection is wrong; the ablation does not separate bad corners from the warp itself.
- English-language receipts only. The built-in sample is synthetic and not a substitute for real-receipt results.

## Future improvements

- Learned receipt-corner detector / segmentation for cluttered scenes.
- Fine-tuned recognizer on faded BIR thermal print; key-information-extraction model for layouts.
- Multi-payer settlements, per-person tax handling, export to Google Sheets.
- Cloud deployment with a hosted OCR service.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `paddlepaddle ... not installed` / `No matching distribution found` | Wrong Python. Recreate the venv with 3.10–3.12 (see Installation) |
| App says no OCR engine installed | `python -m pip install -r requirements.txt` inside the active venv |
| Models download on stage | Run one receipt beforehand; keep a backup sample ready |
| Streamlit not found | Activate the venv; start with `python -m streamlit run app.py` |
