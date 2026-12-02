# Smart Receipt Scanner: Demo Script

CS 176 · Group 5 · Dec 2, 2026

## Before you go on

The demo only works smoothly if the models are cached and both demo receipts are tested, so do these five things first.

- [ ] Laptop plugged in, venv active, `python -m streamlit run app.py` running, browser open on **Scan Receipt**.
- [ ] Scan one receipt end to end so the PaddleOCR models are cached (the first run is slow).
- [ ] Test two receipts in the app: a clean one (try `IMG_7946` or `IMG_7947`) and one that gets a flagged row (try `IMG_7949` or `IMG_7953`). If either behaves differently from this script, swap in one that does.
- [ ] `outputs/` holds the PaddleOCR CSVs so the **Evaluation** page loads; the chart PNG is on your results slide.
- [ ] Wi-Fi off for one full rehearsal, notifications silenced, built-in sample receipt ready as backup.

**Who does what:** Bernadette drives the app the whole time. Anika narrates the demo through step 3, Bernadette narrates steps 4 to 7 while clicking.

## Script, 0:00 to 4:30

**Slide 1: Problem (0:00 to 1:00). Anika**

> "Has anyone here split a dinner bill and then spent ten minutes arguing about who owes what? Logging expenses and splitting group bills by hand is slow, and mistakes carry over when friends settle up. Receipts make it worse. Philippine BIR thermal receipts are faded, creased, and usually photographed at an angle with glare. Existing scanners are built for foreign formats, and worse, they fail silently: they hand you a wrong total and you never know. Our users are students and friend groups who split bills regularly."

**Slide 2: Solution (1:00 to 2:00). Bernadette**

> "Smart Receipt Scanner is a Streamlit app that turns a receipt photo into editable, checked expense data in four steps. One: clean up the photo with classical computer vision. Two: read it with a pretrained OCR model and parse the items and totals. Three: check that the numbers add up, and flag anything unreliable for review instead of trusting it. Four: split the bill among friends. Our point isn't only reading receipts. It's knowing when a reading can't be trusted."

**Slide 3: CV pipeline (2:00 to 3:30). Anika**

> "The first stage is classical OpenCV. Canny edge detection finds sharp changes in intensity. We take the largest four-sided contour as the receipt, then a four-point perspective transform flattens it into an upright rectangle. If the edges are blocked, the user can drag the corners by hand. Next, lighting. We estimate the paper background with a morphological closing, which removes the thin dark text, then divide the image by it to cancel shadows. CLAHE boosts contrast tile by tile with a clip limit, so noise isn't amplified. We also test adaptive thresholding. Those choices give us four configurations: raw, warped, warped plus lighting correction, and warped plus binarisation. I'll show the comparison at the end."

**Slide 4: Models (3:30 to 4:30). Bernadette**

> "For reading text we use PaddleOCR. It's pretrained; we trained nothing. It has two models. The detector, PP-OCRv6 medium det, is DB-style: it predicts where text pixels are and turns that into boxes. The recognizer, PP-OCRv6 medium rec, reads each cropped box and outputs characters through a CTC head. Both use the PPLCNetV4 backbone, and the recognizer adds a light SVTR neck, which combines convolution for local detail with self-attention for context. Our baseline is Tesseract 5.4, a classical LSTM engine, so we can compare deep learning against non-deep learning. Every box gets a confidence score, and we use it to colour boxes and flag rows. After OCR, our parser groups boxes into rows, extracts item, quantity and price with peso-specific cleanup, and picks the real TOTAL by keyword priority, so VATable Sales or Cash Tendered don't get mistaken for it."

## Live demo, 4:30 to 7:30

Bernadette clicks throughout. Each step shows what to click, then what to say. Replace the receipt names if you tested different ones.

1. **Upload the clean receipt (4:30, Anika).** On **Scan Receipt**, upload `IMG_7946`. Point at the detected outline, then the warped and lighting-normalised versions.

   > "This is a real receipt from our set of 15. The app finds the receipt outline, flattens it, and corrects the lighting. One honest note I'll come back to: for PaddleOCR the raw image actually scored best, so this stage matters most for Tesseract. It's also what powers the manual corner fallback."
2. **Run OCR (5:00, Anika).** Click **Run OCR and extract receipt**. It takes about 10 seconds on CPU, so talk through the wait.

   > "PaddleOCR is running on CPU, about ten seconds. Each box is coloured by confidence: green is confident, orange is borderline, red means review."
3. **Show the parsed result (5:30, Anika).** Point at the items table and the total.

   > "The parser grouped the boxes into rows and pulled out each item, quantity and price, plus the total. That's what you'd otherwise type by hand."
4. **Switch to the flagged receipt (6:00, Bernadette).** Upload the second receipt (`IMG_7949` or `IMG_7953`), run OCR, and point at the flagged row. Fix it in the table.

   > "This one is harder. The app flagged this row for review, so I check it against the receipt and correct it right here. We don't silently trust the OCR."
5. **Show reconciliation (6:30, Bernadette).** Point at the check result and the hint.

   > "Reconciliation adds up the items, applies any discount or service charge, and compares to the printed total. Philippine prices are VAT-inclusive, so we don't add VAT on top. If the numbers don't match, we say so, with a hint, instead of trusting the OCR."
6. **Send to Split Bill (7:00, Bernadette).** Click **Send to Split Bill**. Add Bernadette and Anika, tick who had each item, pick who paid.

   > "Now the part friends care about. I add the two of us, tick who had what, and say who paid. Shared costs split proportionally, exact to the centavo, and the app gives the minimal who-pays-whom."
7. **Save and show history (7:20, Bernadette).** Click **Save to history**, then open the **Evaluation** page.

   > "The reviewed receipt is saved to history, and the Evaluation page holds our results, which Anika will walk through."

## Script, 7:30 to 10:00

**Slide 5: Results (7:30 to 9:00). Anika.** Show `ablation_paddle_vs_tesseract.png`.

> "We tested on 15 real receipts, hand-transcribed as ground truth, under four preprocessing configurations and two OCR engines. We expected preprocessing to help. It was more interesting than that. For PaddleOCR, the raw image was best: character error rate 0.136 and 9 of 15 exact totals. Warping lost two correct totals and gained none, and binarisation was worst at 5 of 15. For Tesseract it was the opposite story, but only for geometry. Warping cut its error rate from 0.49 to 0.33 on all 15 receipts and raised exact totals from 4 to 7. Lighting correction and binarisation then made Tesseract worse.
>
> Our explanation, which is a hypothesis we did not isolate, is that PaddleOCR's models are trained with heavy augmentation, so they already handle tilt and uneven light, while Tesseract needs the page straightened. The bigger lesson is that reading the text isn't the limit. Even with the best engine, 6 of 15 receipts never had the right total in any configuration. That's exactly why we built the reconciliation check: 14 of 15 receipts were flagged for review."

**Slide 6: Limits and future work (9:00 to 9:40). Bernadette**

> "We want to be upfront about limits. Fifteen receipts is a small set, and twelve are flat, so our tilt and crumpled results are anecdotes, not evidence. One long receipt holds 27 of the 60 ground-truth items, so item metrics lean on it. The flag is conservative: it rarely misses an error, but it also flags almost everything, so it isn't selective yet. We evaluated on our own real receipts only; public datasets like SROIE and CORD are future work. And the parser is rule-based and tuned to common Philippine layouts. Next steps are more receipts per condition, a stronger extraction step, a learned corner detector, and possibly fine-tuning the recognizer on faded thermal print."

**Slide 7: Wrap-up (9:40 to 10:00). Both**

> Anika: "Our takeaway: preprocessing choices measurably change OCR quality, but they help different engines differently, so you have to measure."
>
> Bernadette: "And a scanner is only useful if it tells you when not to trust it. Thank you. We're happy to take questions."

## If something breaks

| Problem | What to do | What to say |
| --- | --- | --- |
| OCR is slow | Keep talking about the confidence colours | "About ten seconds on CPU; Tesseract is faster but much less accurate." |
| Outline is wrong | Tick **Adjust receipt corners manually** and drag the corners | "This is our fallback for when edges are blocked." |
| App crashes or camera fails | Restart Streamlit, or upload a saved photo; use the built-in sample if needed | "We keep a sample ready, and the results slide has the real numbers." |
| OCR reads a total wrong | Show the flag and the reconciliation hint | "This is exactly the case the flag exists for." |
| A question you can't answer | Say what you measured and what you didn't | "We didn't isolate that. Here's what we'd test next." |

A full Q&A list with answers based on your real numbers is in `docs/PRESENTATION.md`.
