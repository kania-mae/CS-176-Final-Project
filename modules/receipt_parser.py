"""Layout-aware receipt parsing: OCR boxes -> rows -> classified rows -> structured receipt.

Steps
1. Row grouping: boxes are clustered by vertical centre (tolerance from median box height)
   and sorted left-to-right, so "ITEM NAME" and its price end up on the same row.
2. Row classification with keyword priority (TOTAL vs SUBTOTAL vs VATable Sales, ...).
3. Item extraction: names, quantities, unit price vs line total, multi-line names.
4. Review flags: low OCR confidence, guessed quantity, repaired digits, inconsistent maths.
"""
import re
import statistics

from modules.ocr_engine import box_bounds

LOW_CONFIDENCE = 0.80

# BIR receipts often print a VAT code glued to the price: 398.00V, 0.00VE, 120.00Z
VAT_CODE = r"(?:(?i:V[EZX]?|NV|[EZXN]))?"
AMOUNT_RE = re.compile(
    r"(?<![\w.,/])(?P<neg>[-\u2212\u2013]\s*)?(?P<paren>\()?\s*(?:\u20b1|PHP|Php|P)?\s*"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)[.,](?P<dec>\d{2})(?P<paren2>\))?" + VAT_CODE + r"(?![\d\w])"
)
# digits that OCR confuses with letters, only repaired inside number-like tokens
CONFUSION_RE = re.compile(r"(?<![A-Za-z])[\dOoSsIl|]*\d[\dOoSsIl|]*[.,][\dOoSsIl|]{2}(?=" + VAT_CODE + r"(?![A-Za-z\d]))")
CONFUSION_MAP = str.maketrans({"O": "0", "o": "0", "S": "5", "s": "5", "I": "1", "l": "1", "|": "1"})
DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")

RE_SUBTOTAL = re.compile(r"sub\s*-?\s*total")
RE_CHANGE = re.compile(r"\bchange\b")
RE_TENDER = re.compile(r"\b(cash|tendered|gcash|maya|paymaya|card|visa|mastercard|credit|debit|payment)\b")
RE_VAT = re.compile(r"\bvat(able)?\b|vat[\s-]*exempt|zero[\s-]*rated|non[\s-]*vat")
RE_SERVICE = re.compile(r"service\s*(charge|chrg|chg|fee)|svc\s*(charge|chrg|chg)")
RE_DISCOUNT = re.compile(r"discount|\bdisc\b|senior|\bpwd\b|promo|coupon|voucher|\bless\b")
RE_TOTAL_STRONG = re.compile(r"grand\s*total|amount\s*due|total\s*due|total\s*amount|amt\s*due|net\s*(amount|total)|"
                             r"amount\s*to\s*pay|total\s*(inc|incl|including)\b|^(sale\s*)?amount\b")
# Senior/PWD sales are VAT-exempt: "Less 12% VAT" is a deduction; some POS add it back ("Add 12% VAT")
RE_VAT_LESS = re.compile(r"^less\b.*\bvat\b|\bvat\s*deduction\b")
RE_VAT_ADD = re.compile(r"^add\b.*\bvat\b")
RE_SALES_INFO = re.compile(r"\bsales\b")  # "Gross Sales", "Sales Senior Citizen": summary lines, not items
RE_COUNT = re.compile(r"^\d+ items?\b|\bitem s\b|\bno of items\b|\bnumber of items\b|\bitems? sold\b")
RE_VAT_CODE_ITEM = re.compile(r"^\s*\((?:V|VE|VZ|E|Z|X|N)\)", re.I)  # SM-style "(V) ITEM NAME 99.00"
RE_UNIT_DETAIL = re.compile(r"^\s*\d+(?:[.,]\d+)?\s*[xX@]\s*(?:₱|PHP|Php|P)?\s*[\d,]+[.,]\d{2}\s*$")  # "2 X 28.50"
RE_TOTAL_EXCLUDED = re.compile(r"total\s*(items?|qty|quantity|pcs|savings?|discount|vat)")
RE_TOTAL_WEAK = re.compile(r"total\s*sales")
RE_TOTAL = re.compile(r"\btotal\b")
RE_META = re.compile(r"^(tel|tin|vat\s*reg|min|ptu|permit|invoice|official|or|si|sn|cashier|terminal|"
                     r"table|server|date|time|guests?|pax|thank|please)\b")

TOTAL_PRIORITY = {"total_strong": 3, "total": 2, "total_weak": 1}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%/ -]+", " ", text.lower())).strip()


def classify_row(text: str) -> str:
    """Return the row kind: subtotal, change, tender, vat, vat_less, vat_add, service, discount,
    total_*, meta, text."""
    if RE_VAT_CODE_ITEM.match(text):
        return "text"
    if RE_UNIT_DETAIL.match(text):
        return "meta"
    t = _norm(text)
    if RE_SUBTOTAL.search(t):
        return "subtotal"
    if RE_COUNT.search(t):
        return "meta"
    if RE_CHANGE.search(t):
        return "change"
    if RE_TENDER.search(t):
        return "tender"
    if RE_TOTAL_EXCLUDED.search(t):
        return "meta"
    if RE_TOTAL_STRONG.search(t):
        return "total_strong"
    if RE_VAT_LESS.search(t):
        return "vat_less"
    if RE_VAT_ADD.search(t):
        return "vat_add"
    if RE_VAT.search(t):
        return "vat"
    if RE_SALES_INFO.search(t) and not RE_TOTAL_WEAK.search(t) and not re.search(r"discount|\bdisc\b|\bless\b", t):
        return "meta"
    if RE_SERVICE.search(t):
        return "service"
    if RE_DISCOUNT.search(t):
        return "discount"
    if RE_TOTAL_WEAK.search(t):
        return "total_weak"
    if RE_TOTAL.search(t):
        return "total"
    if RE_META.search(t):
        return "meta"
    return "text"


def fix_digit_confusions(text: str):
    """Repair O/0, S/5, I/l/1 confusions inside number-like tokens. Returns (text, changed)."""
    changed = False

    def repair(match):
        nonlocal changed
        fixed = match.group(0).translate(CONFUSION_MAP)
        changed = changed or fixed != match.group(0)
        return fixed
    return CONFUSION_RE.sub(repair, text), changed


def find_amounts(text: str):
    """All money amounts in the text as (value, start, end); parentheses / minus mean negative."""
    found = []
    for m in AMOUNT_RE.finditer(text):
        value = float(f"{m.group('int').replace(',', '')}.{m.group('dec')}")
        if m.group("neg") or (m.group("paren") and m.group("paren2")):
            value = -value
        found.append((value, m.start(), m.end()))
    return found


def group_rows(lines):
    """Cluster OCR lines into visual rows. Falls back to one row per line when boxes are missing."""
    if not lines:
        return []
    if not all(l.get("box") for l in lines):
        return [{"text": l["text"], "confidence": l["confidence"]} for l in lines]
    items = []
    for l in lines:
        x0, y0, x1, y1 = box_bounds(l["box"])
        items.append({"x": x0, "cy": (y0 + y1) / 2, "h": max(y1 - y0, 1), "text": l["text"], "conf": l["confidence"]})
    tolerance = max(4.0, 0.6 * statistics.median(i["h"] for i in items))
    items.sort(key=lambda i: i["cy"])
    clusters = []
    for item in items:
        if clusters and abs(item["cy"] - statistics.fmean(c["cy"] for c in clusters[-1])) <= tolerance:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    rows = []
    for cluster in clusters:
        cluster.sort(key=lambda i: i["x"])
        rows.append({"text": "  ".join(i["text"] for i in cluster), "confidence": min(i["conf"] for i in cluster)})
    return rows


def _extract_qty(name_part: str):
    """Return (qty or None, name without the qty token, source). source: 'explicit' | 'column' | None."""
    s = name_part.strip()
    m = re.match(r"^(\d{1,2})\s*[xX@]\s*(?=\S)", s)
    if m:
        return int(m.group(1)), s[m.end():].strip(), "explicit"
    m = re.search(r"\s[xX]\s*(\d{1,2})\s*$", s)
    if m:
        return int(m.group(1)), s[:m.start()].strip(), "explicit"
    m = re.search(r"\bqty[:\s]*(\d{1,2})\b", s, re.I)
    if m:
        return int(m.group(1)), (s[:m.start()] + " " + s[m.end():]).strip(), "explicit"
    m = re.search(r"\s(\d{1,2})\s*$", s)
    if m and 1 <= int(m.group(1)) <= 10:
        return int(m.group(1)), s[:m.start()].strip(), "column"
    m = re.match(r"^(\d{1,2})\s+(?=[A-Za-z])", s)
    if m and 1 <= int(m.group(1)) <= 10:
        return int(m.group(1)), s[m.end():].strip(), "column"
    return None, s, None


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", name)
    return name.strip(" -:*@#.,|_\u20b1").strip()


def _parse_item_row(text, confidence, pending_name):
    """Turn one row with amounts into an item dict (or a discount marker for negative lines)."""
    flags = []
    text, repaired = fix_digit_confusions(text)
    if repaired:
        flags.append("digits repaired (O/0, S/5)")
    amounts = find_amounts(text)
    if re.fullmatch(r"\s*" + VAT_CODE + r"\s*", text[amounts[-1][2]:]):  # "P100.00 E": drop the VAT code
        text = text[:amounts[-1][2]]
    name_part = text
    for _, start, end in sorted(amounts, key=lambda a: -a[1]):
        name_part = name_part[:start] + " " + name_part[end:]
    qty, name, source = _extract_qty(name_part)
    name = _clean_name(name)

    if not re.search(r"[A-Za-z]{2,}", name):
        if pending_name:
            name = pending_name
        else:
            return None
    elif pending_name and (re.search(r"(with|w/|and|&|,|-)\s*$", pending_name, re.I)
                           or len(re.findall(r"[A-Za-z]", name)) <= 2):  # "30 ML" continues the name above
        name = f"{pending_name} {name}"

    values = [a[0] for a in amounts]
    if values[-1] < 0:
        return {"discount": abs(values[-1]), "name": name, "flags": flags}

    if len(values) >= 2 and values[-2] > 0:
        unit, line = values[-2], values[-1]
        if qty is None:
            ratio = line / unit if unit else 0
            if ratio >= 1.99 and abs(ratio - round(ratio)) < 0.01:
                qty = int(round(ratio))
            else:
                qty = 1
                unit = line
                flags.append("two amounts on row; used the last as line total")
        elif abs(unit * qty - line) > max(0.05, 0.01 * line):
            unit = round(line / qty, 2)
            flags.append("unit price x qty does not equal line total")
    else:
        line = values[-1]
        qty = qty or 1
        unit = round(line / qty, 2)
    if source == "column" and qty > 1 and len(values) < 2:
        flags.append(f"quantity {qty} guessed from the row layout")
    if confidence < LOW_CONFIDENCE:
        flags.append(f"low OCR confidence ({confidence:.2f})")
    return {"Item": name, "Quantity": qty, "Unit Price": round(unit, 2), "Line Total": round(line, 2),
            "Flags": "; ".join(flags), "Confidence": round(confidence, 3)}


def parse_receipt(ocr_lines):
    """Parse OCR lines into a structured receipt.

    Returns a dict with items (list of dict: Item, Quantity, Unit Price, Line Total, Flags,
    Confidence), receipt_total, subtotal, discount, service_charge, vat_amount, cash, change,
    merchant, date, rows (debug: each row with its classification) and warnings.
    """
    rows = group_rows(ocr_lines)
    result = {"items": [], "receipt_total": None, "subtotal": None, "discount": 0.0, "service_charge": 0.0,
              "vat_amount": None, "cash": None, "change": None, "merchant": None, "date": None,
              "rows": [], "warnings": []}
    best_total = (0, -1, None)  # (priority, row index, value)
    pending_name = None

    classified = []
    for index, row in enumerate(rows):
        raw = row["text"].strip()
        text, _ = fix_digit_confusions(raw)
        kind = classify_row(text)
        amounts = find_amounts(text)
        classified.append((raw, text, kind, amounts))
        if kind in TOTAL_PRIORITY and amounts:
            priority = TOTAL_PRIORITY[kind]
            if (priority, index) > best_total[:2]:
                best_total = (priority, index, abs(amounts[-1][0]))

    # Below the final total is the footer (payment, VAT breakdown, card slip, repeated discounts),
    # so items and adjustments are read only above it. The cut is the first total row that already
    # shows the final amount: "TOTAL 76.00 / Senior Disc -3.80 / TOTAL 72.20 / Amount Due 72.20"
    # keeps the discount and stops at "TOTAL 72.20".
    body_end = len(rows)
    if best_total[2] is not None:
        body_end = next(i for i, (_, _, k, a) in enumerate(classified)
                        if k in TOTAL_PRIORITY and a and abs(abs(a[-1][0]) - best_total[2]) <= 0.005)

    for index, (raw, text, kind, amounts) in enumerate(classified):
        row = rows[index]
        body = index < body_end
        letters = bool(re.search(r"[A-Za-z]{2,}", text))
        debug = {"row": raw, "kind": kind, "confidence": round(row["confidence"], 2)}

        if result["date"] is None:
            date = DATE_RE.search(text)
            if date:
                result["date"] = date.group(1)

        if kind in TOTAL_PRIORITY:
            pass
        elif kind == "subtotal" and amounts:
            result["subtotal"] = abs(amounts[-1][0])
        elif kind in ("discount", "vat_less") and amounts and body:
            result["discount"] += abs(amounts[-1][0])
        elif kind == "vat_add" and amounts and body:
            result["discount"] -= abs(amounts[-1][0])
        elif kind == "service" and amounts and body:
            result["service_charge"] += abs(amounts[-1][0])
        elif kind == "vat" and amounts and not re.search(r"vatable|exempt|zero|reg", _norm(text)):
            result["vat_amount"] = abs(amounts[-1][0])
        elif kind == "tender" and amounts:
            result["cash"] = abs(amounts[-1][0])
        elif kind == "change" and amounts:
            result["change"] = abs(amounts[-1][0])
        elif kind == "text" and amounts and body:
            parsed = _parse_item_row(raw, row["confidence"], pending_name)
            if parsed is None:
                debug["kind"] = "text"
            elif "discount" in parsed:
                result["discount"] += parsed["discount"]
                debug["kind"] = "discount"
            else:
                result["items"].append(parsed)
                debug["kind"] = "item"
        if debug["kind"] in ("item",) or kind != "text":
            pending_name = None
        elif letters and not amounts and len(text) >= 3 and not RE_META.search(_norm(text)):
            pending_name = _clean_name(text)
            debug["kind"] = "text"
        else:
            pending_name = None

        if result["merchant"] is None and index < 5 and letters and not amounts and kind == "text" \
                and len(re.findall(r"[A-Za-z]", text)) >= 3:
            result["merchant"] = _clean_name(text).title()
        result["rows"].append(debug)

    result["receipt_total"] = best_total[2]
    if result["receipt_total"] is None:
        result["warnings"].append("No final total was found; enter it manually.")
    if not result["items"]:
        result["warnings"].append("No item rows were recognised; add them in the table.")
    result["discount"] = round(max(result["discount"], 0.0), 2)
    result["service_charge"] = round(result["service_charge"], 2)
    return result
