# 10-minute presentation plan (CS 176 demo: Dec 2 / 4)

The rubric weights **Technical Implementation (35)** and **Model Understanding (15)** most, so spend the time on
the pipeline, the models, and the evidence. Both of you must be able to answer questions on any part.

| Time | Section | Who | What to show |
|---|---|---|---|
| 0:00–1:00 | Problem | Anika | Manual transcription is slow and error-prone; BIR thermal receipts are messy; existing apps hide their failures |
| 1:00–2:00 | Solution | Bernadette | One slide: photo → clean → OCR → parse → reconcile → split |
| 2:00–3:30 | CV pipeline | Anika | Original vs. detected outline vs. warped vs. illumination-normalised (the app shows this live) |
| 3:30–4:30 | Models | Bernadette | PaddleOCR detector + recognizer, EasyOCR fallback, Tesseract baseline; pretrained, no training |
| 4:30–7:30 | Live demo | Both | Checklist below |
| 7:30–8:30 | Results | Anika | Ablation chart A–D, total accuracy, CER/WER, flag precision/recall (Evaluation page) |
| 8:30–9:15 | Limits and future | Bernadette | Honest failure cases; what you would do next |
| 9:15–10:00 | Wrap-up | Both | Takeaway: preprocessing choices measurably change OCR quality |

## Live demo checklist

1. Open **Scan Receipt**, upload a real BIR thermal receipt you have already tested.
2. Show the detected outline and the warped / illumination-normalised image.
3. Run OCR; point out the box colours (green / orange / red).
4. Show the parsed items and one flagged row; fix it in the table.
5. Show the reconciliation result (and, if you have one, a case with a discount or service charge).
6. **Send to Split Bill**; assign items to Bernadette and Anika; show who pays whom.
7. **Save to history**; show the Evaluation page.

**Safety net:** use the built-in sample if the camera or lighting misbehaves; keep a second tested receipt ready;
run one scan before presenting so models are cached; do not rely on internet during the demo.

## Likely questions

- **Why classical CV for preprocessing but deep learning for OCR?** Geometry and lighting are well-posed problems
  that classical methods solve cheaply and explainably; reading characters is where learned models win.
- **How does Canny-based detection fail?** Receipt and background of similar colour, occluded edges, busy
  backgrounds. A second brightness-based detector and manual corners are the fallbacks.
- **What is CLAHE?** Contrast-limited adaptive histogram equalisation: it boosts contrast per tile with a clip limit
  so noise is not amplified.
- **Why divide by the background?** The closing operation removes thin dark text and leaves the paper; dividing by it
  cancels shadows and uneven lighting.
- **Why is OCR confidence not enough?** A confidently read wrong digit still breaks the bill. Reconciliation checks
  the arithmetic independently of confidence.
- **Why is VAT not added to the total?** Philippine receipts print VAT-inclusive prices.
- **What are the detector and recognizer?** The detector finds text regions; the recognizer transcribes each cropped
  region. State the exact model names printed by your installed PaddleOCR version.
- **Did you train anything?** No — pretrained models; the contribution is preprocessing, parsing, validation and
  evaluation.
- **What do the ablation numbers show?** Use your real results; explain *why* a configuration helped or hurt.
