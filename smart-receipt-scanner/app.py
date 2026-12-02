"""Smart Receipt Scanner - Streamlit app (CS 176 Final Project, Group 5)."""
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from modules import database as db
from modules.bill_splitter import split_bill
from modules.ocr_engine import ENGINE_LABELS, available_engines, draw_ocr_boxes, engine_info, run_ocr
from modules.preprocessing import CONFIGS, limit_size, preprocess_receipt
from modules.receipt_detection import detect_receipt_corners, draw_corners, order_points
from modules.receipt_parser import parse_receipt
from modules.reconciliation import reconcile

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "samples" / "sample_receipt_photo.jpg"
PAGES = ["Scan Receipt", "Split Bill", "Expense History", "Evaluation", "About"]

st.set_page_config(page_title="Smart Receipt Scanner", page_icon="🧾", layout="wide")
db.init_db()


# ------------------------------------------------------------------ small helpers
def _stretch(fn, *args, **kwargs):
    """Call a Streamlit widget full-width across Streamlit versions (width= vs use_container_width=)."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:  # noqa: BLE001 - older Streamlit versions only know use_container_width
        return fn(*args, use_container_width=True, **kwargs)


def peso(value) -> str:
    return "—" if value is None else f"₱{value:,.2f}"


def load_image(data: bytes) -> np.ndarray:
    """Decode, honour the phone's EXIF rotation, convert to RGB and cap the size."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return limit_size(np.array(img))


def reset_scan_state():
    for key in ("scan", "split_items", "split_total", "split_extras", "split_merchant"):
        st.session_state.pop(key, None)


def items_from_df(df: pd.DataFrame):
    """Clean rows from the editor into dicts used by the splitter and the database."""
    out = []
    for _, r in df.iterrows():
        name = str(r.get("Item") or "").strip()
        if not name or name.lower() == "nan" or pd.isna(r.get("Line Total")):
            continue
        qty = 1 if pd.isna(r.get("Quantity")) else float(r["Quantity"])
        unit = None if pd.isna(r.get("Unit Price")) else float(r["Unit Price"])
        out.append({"name": name, "quantity": qty, "unit_price": unit, "line_total": float(r["Line Total"])})
    return out


# ------------------------------------------------------------------ page: scan
def page_scan():
    st.title("🧾 Scan a receipt")
    st.caption("Photo → OpenCV cleanup → OCR → structured items → reconciliation. Always review before splitting.")

    mode = st.radio("Input", ["Upload a photo", "Use webcam", "Built-in sample"], horizontal=True)
    data = None
    if mode == "Upload a photo":
        file = st.file_uploader("Choose a receipt image", type=["png", "jpg", "jpeg"])
        data = file.getvalue() if file else None
    elif mode == "Use webcam":
        shot = st.camera_input("Take a photo of the receipt")
        data = shot.getvalue() if shot else None
    elif SAMPLE.exists():
        data = SAMPLE.read_bytes()
    else:
        st.warning("Sample not found. Run `python scripts/make_sample_receipt.py`.")

    if data is None:
        st.info("Upload a JPG/PNG, take a photo, or pick the built-in sample to try the pipeline.")
        return

    img_hash = hashlib.md5(data).hexdigest()[:12]
    if st.session_state.get("img_hash") != img_hash:
        reset_scan_state()
        st.session_state["img_hash"] = img_hash
    image = load_image(data)
    h, w = image.shape[:2]

    # --- settings
    engines = available_engines()
    if not engines:
        st.error("No OCR engine is installed. Install PaddleOCR (Python 3.10–3.12) or EasyOCR — see README.")
    with st.expander("⚙️ Processing options", expanded=False):
        c1, c2 = st.columns(2)
        config = c1.selectbox("Preprocessing configuration", list(CONFIGS), index=2, format_func=CONFIGS.get,
                              help="The same four configurations are compared in the ablation study.")
        engine = c2.selectbox("OCR engine", ["auto"] + engines,
                              format_func=lambda e: "Auto (PaddleOCR → EasyOCR → Tesseract)" if e == "auto" else ENGINE_LABELS[e])
        manual = st.toggle("Adjust receipt corners manually", value=False,
                           help="Use when automatic detection missed the receipt outline.")

    # --- corners (auto-detect once per image, optional manual override)
    cache_key = f"corners_{img_hash}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = detect_receipt_corners(image)
    auto_corners, detect_info = st.session_state[cache_key]
    corners = auto_corners
    if manual:
        base = order_points(auto_corners) if auto_corners is not None else np.array(
            [[0.05 * w, 0.05 * h], [0.95 * w, 0.05 * h], [0.95 * w, 0.95 * h], [0.05 * w, 0.95 * h]])
        st.caption("Drag each corner as a percentage of the image width/height.")
        chosen = []
        for i, label in enumerate(["Top-left", "Top-right", "Bottom-right", "Bottom-left"]):
            cx, cy = st.columns(2)
            x = cx.slider(f"{label} x %", 0, 100, int(round(100 * base[i][0] / w)), key=f"{img_hash}_x{i}")
            y = cy.slider(f"{label} y %", 0, 100, int(round(100 * base[i][1] / h)), key=f"{img_hash}_y{i}")
            chosen.append([x / 100 * w, y / 100 * h])
        corners = np.array(chosen, dtype="float32")

    processed, pinfo = preprocess_receipt(image, config, corners=corners, auto_detect=False)

    st.subheader("1 · Image preprocessing")
    left, right = st.columns(2)
    with left:
        _stretch(st.image, draw_corners(image, corners) if config != "A" else image,
                 caption="Original" + (" with detected receipt outline" if corners is not None and config != "A" else ""))
    with right:
        _stretch(st.image, processed, caption=pinfo["label"])
    st.caption(pinfo["note"] if not manual else pinfo["note"] + " (manual corners)")
    if corners is None and config != "A" and not manual:
        st.warning("Receipt outline not found — OCR will run on the full frame. Enable manual corners above for a better result.")

    # --- OCR
    st.subheader("2 · Read the text")
    if st.button("Run OCR and extract receipt", type="primary", disabled=not engines):
        try:
            with st.spinner("Reading the receipt… the first run may download model weights."):
                result = run_ocr(processed, engine)
                parsed = parse_receipt(result["lines"])
            st.session_state["scan"] = {"hash": img_hash, "result": result, "parsed": parsed, "processed": processed,
                                        "config": config, "run": st.session_state.get("run_counter", 0) + 1}
            st.session_state["run_counter"] = st.session_state["scan"]["run"]
        except Exception as exc:  # noqa: BLE001
            st.error(f"OCR could not run: {exc}")
            st.info("Check the Installation section of README.md, then share the full terminal output if it persists.")

    scan = st.session_state.get("scan")
    if not scan or scan["hash"] != img_hash:
        return
    result, parsed = scan["result"], scan["parsed"]
    key = f"{img_hash}_{scan['run']}"
    for note in result["notes"]:
        st.caption(f"ℹ️ {note}")
    st.success(f"{ENGINE_LABELS[result['engine']]} read {len(result['lines'])} text regions in {result['seconds']:.1f}s.")

    a, b = st.columns(2)
    with a:
        _stretch(st.image, draw_ocr_boxes(scan["processed"], result["lines"]),
                 caption="OCR boxes: green ≥ 0.85, orange ≥ 0.60, red below (needs review)")
    with b:
        st.text_area("Recognised text", "\n".join(r["row"] for r in parsed["rows"]), height=320)
    with st.expander("How each row was understood"):
        _stretch(st.dataframe, pd.DataFrame(parsed["rows"]))

    # --- review table
    st.subheader("3 · Review and correct")
    for warning in parsed["warnings"]:
        st.warning(warning)
    if parsed["merchant"] or parsed["date"]:
        st.caption(f"Detected merchant: **{parsed['merchant'] or '—'}** · date: **{parsed['date'] or '—'}**")
    columns = ["Item", "Quantity", "Unit Price", "Line Total", "Flags"]
    df = pd.DataFrame(parsed["items"], columns=columns) if parsed["items"] else \
        pd.DataFrame([{"Item": "", "Quantity": 1, "Unit Price": 0.0, "Line Total": 0.0, "Flags": ""}])
    flagged = int((df["Flags"].fillna("") != "").sum())
    if flagged:
        st.info(f"⚠️ {flagged} row(s) are flagged for review — see the Flags column.")
    edited = _stretch(
        st.data_editor, df, num_rows="dynamic", key=f"editor_{key}",
        column_config={
            "Item": st.column_config.TextColumn("Item name"),
            "Quantity": st.column_config.NumberColumn("Qty", min_value=1, step=1),
            "Unit Price": st.column_config.NumberColumn("Unit price (₱)", min_value=0.0, format="%.2f"),
            "Line Total": st.column_config.NumberColumn("Line total (₱)", min_value=0.0, format="%.2f"),
            "Flags": st.column_config.TextColumn("Review flags", disabled=True),
        })
    items = items_from_df(edited)
    computed = round(sum(i["line_total"] for i in items), 2)

    # --- reconciliation
    st.subheader("4 · Reconciliation")
    st.caption("BIR prices already include VAT, so VAT is never added on top. Discounts and service charges are.")
    c1, c2, c3 = st.columns(3)
    discount = c1.number_input("Discount (₱)", min_value=0.0, value=float(parsed["discount"]), step=0.01, key=f"disc_{key}")
    service = c2.number_input("Service charge (₱)", min_value=0.0, value=float(parsed["service_charge"]), step=0.01, key=f"svc_{key}")
    total_in = c3.number_input("Receipt total (₱) — 0 if unreadable", min_value=0.0, step=0.01,
                               value=float(parsed["receipt_total"] or 0.0), key=f"tot_{key}")
    receipt_total = total_in if total_in > 0 else None
    check = reconcile(computed, receipt_total, discount, service)

    m1, m2, m3 = st.columns(3)
    m1.metric("Sum of line items", peso(computed))
    m2.metric("Receipt total", peso(receipt_total))
    m3.metric("Difference", peso(check["difference"]))
    if check["status"] == "matched":
        st.success(f"Reconciled ({check['basis']}). The extraction is internally consistent.")
    elif check["status"] == "mismatch":
        st.warning(f"Totals do not match (expected {peso(check['expected_total'])}). {check['hint']}")
    else:
        st.info(check["hint"])

    # --- actions
    st.subheader("5 · Save or split")
    s1, s2, s3 = st.columns(3)
    status = check["status"]
    if s1.button("💾 Save to history", disabled=not items):
        rid = db.save_receipt(items, parsed["merchant"], parsed["date"], receipt_total, status, result["engine"], scan["config"])
        st.success(f"Saved as receipt #{rid}.")
    if s2.button("👥 Send to Split Bill", disabled=not items):
        bill_total = receipt_total if receipt_total is not None else computed
        st.session_state.update(split_items=items, split_total=bill_total,
                                split_extras=round(bill_total - computed, 2), split_merchant=parsed["merchant"])
        st.success("Sent! Open **Split Bill** in the sidebar.")
    s3.download_button("⬇️ Download CSV", edited.to_csv(index=False).encode("utf-8"), "receipt_items.csv", "text/csv")


# ------------------------------------------------------------------ page: split
def page_split():
    st.title("👥 Split the bill")
    items = st.session_state.get("split_items")
    if not items:
        st.info("Scan a receipt and press **Send to Split Bill**, or add items below to try it out.")
        manual = st.data_editor(pd.DataFrame([{"Item": "", "Line Total": 0.0}]), num_rows="dynamic", key="manual_items")
        rows = [{"name": str(r["Item"]), "line_total": float(r["Line Total"])} for _, r in manual.iterrows()
                if str(r["Item"]).strip() and pd.notna(r["Line Total"]) and float(r["Line Total"]) > 0]
        if not rows:
            return
        items, total, extras = rows, sum(r["line_total"] for r in rows), 0.0
    else:
        items = [{"name": i["name"], "line_total": i["line_total"]} for i in items]
        total, extras = st.session_state["split_total"], st.session_state["split_extras"]
        if st.session_state.get("split_merchant"):
            st.caption(f"Receipt: **{st.session_state['split_merchant']}**")

    names = st.text_input("Members (comma-separated)", value="Bernadette, Anika")
    members = list(dict.fromkeys(n.strip() for n in names.split(",") if n.strip()))
    if len(members) < 1:
        st.warning("Add at least one member.")
        return

    st.subheader("Who had what?")
    st.caption("An item shared by several people is divided equally among them.")
    everyone = st.checkbox("Share items nobody claimed equally among everyone", value=False)
    assignments = {}
    for index, item in enumerate(items):
        assignments[index] = st.multiselect(f"{item['name']} — {peso(item['line_total'])}", members, key=f"assign_{index}_{'|'.join(members)}")

    st.subheader("Extras and payment")
    c1, c2 = st.columns(2)
    extras = c1.number_input("Service charge (+) / discount (−) / other adjustments (₱)", value=float(extras), step=0.01,
                             help="Spread in proportion to what each person ordered. Prefilled from the receipt total.")
    payer = c2.selectbox("Who paid the bill?", members)

    result = split_bill(items, members, assignments, extras=extras, payer=payer, unassigned_to_everyone=everyone)
    if result["unassigned"]:
        st.warning("Not yet assigned: " + ", ".join(items[i]["name"] for i in result["unassigned"]))

    table = pd.DataFrame({"Items": result["items_subtotal"], "Extras share": result["extras_share"], "Owes in total": result["owed"]})
    _stretch(st.dataframe, table.style.format("₱{:,.2f}"))
    st.metric("Bill split total", peso(result["split_total"]))
    if result["settlements"]:
        st.subheader("Settle up")
        for s in result["settlements"]:
            st.success(f"**{s['from']}** pays **{s['to']}** {peso(s['amount'])}")
    elif not result["unassigned"]:
        st.info("Nobody owes anything.")


# ------------------------------------------------------------------ page: history
def page_history():
    st.title("📚 Expense history")
    receipts = db.list_receipts()
    if not receipts:
        st.info("No saved receipts yet. Scan one and press **Save to history**.")
        return
    df = pd.DataFrame(receipts)
    shown = df[["id", "created_at", "merchant", "receipt_date", "total", "items_total", "status"]]
    _stretch(st.dataframe, shown)
    c1, c2 = st.columns(2)
    c1.metric("Receipts saved", len(df))
    c2.metric("Total spent", peso(float(df["total"].fillna(df["items_total"]).sum())))
    spend = df.assign(amount=df["total"].fillna(df["items_total"]), merchant=df["merchant"].fillna("Unknown"))
    st.subheader("Spending by merchant")
    st.bar_chart(spend.groupby("merchant")["amount"].sum())

    def label(i):
        merchant = df.loc[df["id"] == i, "merchant"].iloc[0]
        return f"#{i} · {'Unknown' if pd.isna(merchant) or not merchant else merchant}"
    choice = st.selectbox("View receipt", list(df["id"]), format_func=label)
    _stretch(st.dataframe, pd.DataFrame(db.get_items(int(choice))).drop(columns=["id", "receipt_id"], errors="ignore"))
    if st.button("🗑️ Delete this receipt"):
        db.delete_receipt(int(choice))
        st.rerun()


# ------------------------------------------------------------------ page: evaluation
def page_evaluation():
    st.title("📊 Evaluation")
    summary_path = ROOT / "outputs" / "eval_summary.csv"
    if not summary_path.exists():
        st.info("No results yet. Put receipts in `dataset/images/` with ground truth in `dataset/ground_truth/`, then run "
                "`python evaluate.py` (see dataset/README.md).")
        return
    summary = pd.read_csv(summary_path)
    st.caption(f"{int(summary['receipts'].max())} receipts × 4 preprocessing configurations.")
    chart = summary.set_index("label")
    st.subheader("Exact total accuracy")
    st.bar_chart(chart["exact_total_accuracy"])
    st.subheader("Character / word error rate (lower is better)")
    st.bar_chart(chart[["cer", "wer"]])
    st.subheader("All metrics")
    _stretch(st.dataframe, summary.round(3))
    for name, title in (("eval_by_condition.csv", "Exact total accuracy by condition"), ("eval_results.csv", "Per-receipt results")):
        path = ROOT / "outputs" / name
        if path.exists():
            with st.expander(title):
                _stretch(st.dataframe, pd.read_csv(path).round(3))


# ------------------------------------------------------------------ page: about
def page_about():
    st.title("About")
    st.write("Smart Receipt Scanner turns photos of Philippine receipts into structured, editable expense data and "
             "splits the bill. Unreliable fields are flagged for review instead of being trusted blindly.")
    st.subheader("Pipeline")
    st.markdown(
        "1. **Preprocessing (OpenCV):** Canny + contours find the receipt, a 4-point perspective transform flattens it, "
        "background division + CLAHE removes shadows (adaptive thresholding is tested as an alternative).\n"
        "2. **OCR:** PaddleOCR (pretrained detector + recognizer), EasyOCR fallback, Tesseract baseline.\n"
        "3. **Parsing:** boxes → rows by vertical-centre clustering → keyword-priority classification → items, quantities, totals.\n"
        "4. **Reconciliation:** line items − discount + service charge vs. the printed total (VAT-inclusive prices).\n"
        "5. **Splitting:** per-item sharing, proportional extras, exact-to-the-centavo settlement.")
    st.subheader("Installed model components")
    _stretch(st.dataframe, pd.DataFrame(engine_info().items(), columns=["Component", "Version"]))
    st.caption("Record the exact PaddleOCR detection/recognition model names from the first-run console log in the final report.")
    st.info("CS 176 Final Project · Group 5 · Bernadette Tan Bernardino · Anika Mae Padilla. OCR is imperfect — review before paying.")


def main():
    with st.sidebar:
        st.header("🧾 Receipt Scanner")
        page = st.radio("Go to", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("CS 176 Final Project · Group 5")
    {"Scan Receipt": page_scan, "Split Bill": page_split, "Expense History": page_history,
     "Evaluation": page_evaluation, "About": page_about}[page]()


main()
