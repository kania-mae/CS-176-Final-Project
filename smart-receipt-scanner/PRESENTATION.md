# 10-minute presentation plan (CS 176 demo: Dec 2 / 4)

The rubric weights **Technical Implementation (35)** and **Model Understanding (15)** most. The story below is built
on our real results (15 receipts, PaddleOCR vs Tesseract, 4 preprocessing configs). Both of you must be able to
answer questions on any slide.

**One-sentence takeaway:** *We hypothesised that classical preprocessing would improve OCR. Measured on 15 real
receipts, it helped the classical engine (Tesseract) only through geometry, did not help the deep-learning engine
(PaddleOCR), and the real bottleneck turned out to be extraction, which our reconciliation check catches.*

Being able to say "our hypothesis was wrong for PaddleOCR, and here is why" is a stronger result than a clean win.

| Time | Section | Who | Slide content |
|---|---|---|---|
| 0:00-1:00 | Problem | Anika | Manual transcription is slow and error-prone; BIR thermal receipts are creased, faded, glary; existing apps hide failures |
| 1:00-2:00 | Solution | Bernadette | One diagram: photo -> clean -> OCR -> parse -> reconcile -> review -> split |
| 2:00-3:30 | CV pipeline | Anika | Original / detected outline / warped / illumination-normalised (live in app). Say what Canny, 4-point warp, background division + CLAHE, adaptive threshold each do |
| 3:30-4:30 | Models | Bernadette | PP-OCRv6_medium_det + PP-OCRv6_medium_rec; Tesseract 5.4.0 baseline; all pretrained, **no training** (see Models notes) |
| 4:30-7:30 | Live demo | Both | Checklist below |
| 7:30-9:00 | Results | Anika | Chart `ablation_paddle_vs_tesseract.png`, then the three findings below |
| 9:00-9:40 | Limits and future | Bernadette | Failure cases, small dataset, extraction is the bottleneck |
| 9:40-10:00 | Wrap-up | Both | The one-sentence takeaway |

## Results slide: what to say

Show the two-panel chart (CER and exact totals, A-D, both engines). Then three points:

1. **PaddleOCR reads better and did not need our preprocessing.** Raw image was best: CER 0.136, 9/15 exact totals.
   Warping dropped to 7/15 (it lost 2 correct totals and gained none); binarisation dropped to 5/15 (CER 0.221).
2. **Tesseract needed the geometry fix, but only that.** Warping cut its CER from 0.490 to 0.334 on all 15 receipts
   and raised exact totals from 4 to 7. Illumination and binarisation then hurt it (CER 0.661 and 0.803).
3. **Reading text is no longer the limit; extraction is.** Even with the best engine, 6 of 15 receipts never had the
   right total in any config, and item recall is 0.45. That is why reconciliation flags matter: 14 of 15 receipts
   were flagged for review in configs A-C.

**Why it happened (say "our hypothesis", not "proven"):** PP-OCR models are trained with heavy augmentation, so they
already tolerate tilt and uneven light; extra processing mostly strips grey-level detail and can crop content when
the detected corners are wrong. Tesseract has no such robustness, so straightening the page helps it.

**Say these caveats yourselves before a grader does:**
- 15 receipts: 12 flat, 2 tilted, 1 crumpled. Tilt and crumpled results (e.g. crumpled 0 of 1 in every config) are
  anecdotes, not evidence.
- One long receipt (`IMG_7944`) holds 27 of the 60 ground-truth items, so item precision/recall is dominated by it.
- Flag recall looks high (0.91-1.00) mostly because almost every receipt is flagged, and 73-100% of receipts
  have a numeric error under our definition. Precision is reported beside it for this reason.
- PaddleOCR took about 10-13 s per receipt on CPU versus about 1 s for Tesseract.

## Models slide: notes (Model Understanding)

Source: [PP-OCRv6 docs](https://www.paddleocr.ai/v3.7.0/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html).

- **Detector (PP-OCRv6_medium_det):** DB-style. It predicts a per-pixel text probability map and turns it into boxes.
  Backbone PPLCNetV4 (a MetaFormer-style block: 3x3 depthwise conv to mix space, then a channel mixer). Neck
  RepLKFPN (large 7x7 kernels for a wider receptive field). Trained with DiceBCE loss, which helps small, dense text.
- **Recognizer (PP-OCRv6_medium_rec):** reads each cropped box. Same PPLCNetV4 backbone, but it shrinks height and
  keeps width so the image becomes a left-to-right sequence. An EncoderWithLightSVTR neck adds local conv plus
  global self-attention. A **CTC** head outputs the characters.
- **Tesseract 5.4.0:** LSTM-based line recogniser, strongest on clean, high-contrast, upright text.
- **Why a deep detector helps on receipts:** it finds small, rotated, low-contrast text that a classical page
  segmenter misses; confidence scores let us colour boxes and flag rows.
- Fill in the PaddleOCR package version from `python -m pip show paddleocr`. You also pinned `paddlepaddle==3.2.2`.

## Live demo checklist (rehearse twice, with the Wi-Fi off)

Pre-demo, the day before or morning of:
- Activate the venv, run `python -m streamlit run app.py`, scan one receipt so models are cached.
- Pick **receipt 1 (works)**: one where config A got the total right and items mostly right, e.g. `IMG_7946` or
  `IMG_7947` (flat, 4-6 items, CER 0.02-0.10). Pick **receipt 2 (flagged)**: one where the app flags a row you can
  fix live, e.g. `IMG_7949` or `IMG_7953`. Confirm both behave in the app before you commit.
- Make sure `outputs/` holds the PaddleOCR CSVs (the Evaluation page reads them). Keep the Tesseract CSVs in
  `outputs/tesseract_backup/` and the chart PNG on the results slide.
- Keep the built-in sample as backup. Close other apps; plug in the laptop (OCR takes about 10 s).

On stage:
1. **Scan Receipt:** upload receipt 1. Show the detected outline, then warped and illumination-normalised views.
2. Say: "On PaddleOCR the raw image scored best, so the preprocessing here is mainly for Tesseract and for
   our ablation." (This is honest and preempts the obvious question.)
3. Run OCR (about 10 s; talk through the box colours while it runs). Point out green/orange/red confidence.
4. Show parsed items and totals, then open receipt 2: show a flagged row, fix it in the table.
5. Show the reconciliation result (match vs mismatch with the plain-language hint).
6. **Send to Split Bill:** assign items to Bernadette and Anika, choose the payer, show who pays whom.
7. **Save to history**, then the **Evaluation** page.

**If something fails:** use the built-in sample; if OCR is slow, say "about 10 s on CPU" and keep narrating; if the
camera misbehaves, upload a saved photo.

## Likely questions (with our actual answers)

- **Did preprocessing help?** Depends on the engine. For Tesseract, warping helped (CER 0.490 -> 0.334; totals 4 -> 7
  of 15). For PaddleOCR, raw was best (totals 9/15 vs 7/15 warped). We think PaddleOCR's training augmentation
  already covers tilt and lighting; we did not isolate this.
- **So why keep the preprocessing?** It is the CV core of the project, it helps the baseline, the app lets users
  fix corners manually, and the ablation is the evidence that tells us when to skip it.
- **Why did warping hurt PaddleOCR?** Possible causes: lost fine detail from resampling, cropped edges when the
  detected corners were off (items matched dropped 6 -> 0 on `IMG_7947` and 5 -> 0 on `IMG_7949` after warping).
  We did not separate bad corners from the warp itself. (Check those two overlays before the demo so you can say which.)
- **Is 15 receipts enough?** No: it shows direction, not significance. Tilt (2) and crumpled (1) are anecdotes.
  Next step is more receipts per condition.
- **Why are the flag numbers so high?** Nearly every receipt gets flagged and most have some numeric error, so
  recall is high almost by construction. The flag is conservative: it rarely misses an error, but it is not selective.
- **Why is OCR confidence not enough?** A confidently wrong digit still breaks the bill; reconciliation checks the
  arithmetic independently.
- **Why not add VAT to the total?** Philippine receipts print VAT-inclusive prices.
- **What is CLAHE?** Contrast-limited adaptive histogram equalisation: it boosts contrast per tile with a clip limit
  so noise is not amplified.
- **Why divide by the background?** Morphological closing removes thin dark text and leaves the paper; dividing by
  it cancels shadows and uneven lighting.
- **Detector vs recognizer?** The detector finds text regions; the recognizer transcribes each crop. Ours are
  PP-OCRv6_medium_det and PP-OCRv6_medium_rec.
- **Did you train anything?** No. Everything is pretrained; our contribution is preprocessing, parsing,
  reconciliation, the app and the evaluation.
- **What would you do next?** More receipts; fix extraction (the real bottleneck: 6/15 receipts never got a correct
  total); learned corner detection; try fine-tuning the recogniser on faded thermal print.
