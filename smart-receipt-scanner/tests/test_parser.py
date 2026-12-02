from modules.receipt_parser import classify_row, find_amounts, fix_digit_confusions, group_rows, parse_receipt
from modules.reconciliation import reconcile


def lines(*texts, conf=0.97):
    """OCR lines stacked top to bottom, no boxes."""
    return [{"text": t, "confidence": conf, "box": None} for t in texts]


def boxed(text, x, y, h=20, w=100, conf=0.95):
    return {"text": text, "confidence": conf, "box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}


def test_chowking_example():
    parsed = parse_receipt(lines(
        "CHOWKING", "CHICKEN LAURIAT 1 189.00", "COKE FLOAT 2 118.00", "HALO-HALO 1 75.00",
        "SUBTOTAL 382.00", "VAT 40.93", "TOTAL 382.00", "CASH 500.00", "CHANGE 118.00"))
    assert [i["Item"] for i in parsed["items"]] == ["CHICKEN LAURIAT", "COKE FLOAT", "HALO-HALO"]
    coke = parsed["items"][1]
    assert coke["Quantity"] == 2 and coke["Line Total"] == 118.00 and coke["Unit Price"] == 59.00
    assert parsed["receipt_total"] == 382.00
    assert parsed["subtotal"] == 382.00 and parsed["cash"] == 500.00 and parsed["change"] == 118.00
    assert parsed["vat_amount"] == 40.93
    assert parsed["merchant"] == "Chowking"


def test_vatable_sales_is_not_the_total():
    parsed = parse_receipt(lines("BURGER 150.00", "VATable Sales 133.93", "VAT-Exempt Sales 0.00",
                                 "VAT Amount 16.07", "TOTAL 150.00"))
    assert parsed["receipt_total"] == 150.00
    assert len(parsed["items"]) == 1


def test_strong_total_beats_plain_total():
    parsed = parse_receipt(lines("PIZZA 300.00", "TOTAL 300.00", "AMOUNT DUE 270.00"))
    assert parsed["receipt_total"] == 270.00


def test_total_items_row_is_ignored():
    parsed = parse_receipt(lines("RICE 20.00", "TOTAL ITEMS 1", "TOTAL 20.00"))
    assert parsed["receipt_total"] == 20.00


def test_discount_and_service_charge():
    parsed = parse_receipt(lines("STEAK 1,000.00", "Senior Citizen Discount 20% 142.86",
                                 "Service Charge 100.00", "TOTAL 957.14"))
    assert parsed["discount"] == 142.86 and parsed["service_charge"] == 100.00
    assert parsed["items"][0]["Line Total"] == 1000.00 and parsed["receipt_total"] == 957.14


def test_negative_line_is_a_discount():
    parsed = parse_receipt(lines("PASTA 250.00", "PROMO -50.00", "TOTAL 200.00"))
    assert parsed["discount"] == 50.00 and len(parsed["items"]) == 1


def test_explicit_quantity_and_unit_price():
    parsed = parse_receipt(lines("2 x LATTE 150.00 300.00", "3x COOKIE 45.00"))
    latte, cookie = parsed["items"]
    assert (latte["Quantity"], latte["Unit Price"], latte["Line Total"]) == (2, 150.00, 300.00)
    assert (cookie["Quantity"], cookie["Unit Price"], cookie["Line Total"]) == (3, 15.00, 45.00)


def test_peso_symbol_and_thousands_separator():
    assert [a[0] for a in find_amounts("TOTAL \u20b1 1,250.50")] == [1250.50]
    assert [a[0] for a in find_amounts("TOTAL PHP2,000.00")] == [2000.00]
    assert [a[0] for a in find_amounts("DISC (76.40)")] == [-76.40]


def test_digit_confusions_repaired_and_flagged():
    fixed, changed = fix_digit_confusions("COKE 1O5.OO")
    assert changed and fixed == "COKE 105.00"
    parsed = parse_receipt(lines("COKE 1O5.OO", "TOTAL 105.00"))
    assert parsed["items"][0]["Line Total"] == 105.00
    assert "digits repaired" in parsed["items"][0]["Flags"]


def test_words_are_not_damaged_by_digit_repair():
    fixed, changed = fix_digit_confusions("Classic Fries 99.00")
    assert fixed == "Classic Fries 99.00" and not changed


def test_low_confidence_is_flagged():
    parsed = parse_receipt(lines("NOODLES 55.00", conf=0.55))
    assert "low OCR confidence" in parsed["items"][0]["Flags"]


def test_multiline_item_name_amount_on_next_row():
    parsed = parse_receipt(lines("HEADER SHOP", "BURGER 100.00", "CRISPY CHICKEN SANDWICH WITH", "CHEESE 189.00"))
    assert parsed["items"][1]["Item"] == "CRISPY CHICKEN SANDWICH WITH CHEESE"


def test_name_row_then_amount_only_row():
    parsed = parse_receipt(lines("BURGER 100.00", "CHICKEN LAURIAT", "189.00"))
    assert parsed["items"][1]["Item"] == "CHICKEN LAURIAT" and parsed["items"][1]["Line Total"] == 189.00


def test_row_grouping_by_vertical_centre():
    ocr = [boxed("COKE FLOAT", 10, 100), boxed("118.00", 400, 104), boxed("HALO-HALO", 10, 140), boxed("75.00", 400, 138)]
    rows = group_rows(ocr)
    assert [r["text"] for r in rows] == ["COKE FLOAT  118.00", "HALO-HALO  75.00"]
    assert len(parse_receipt(ocr)["items"]) == 2


def test_classify_rows():
    assert classify_row("SUB TOTAL 10.00") == "subtotal"
    assert classify_row("Grand Total") == "total_strong"
    assert classify_row("VATable Sales") == "vat"
    assert classify_row("Cash Tendered") == "tender"
    assert classify_row("Svc Chg 10%") == "service"


def test_date_and_missing_total_warning():
    parsed = parse_receipt(lines("CAFE", "Date: 11/30/2026 12:45", "LATTE 120.00"))
    assert parsed["date"] == "11/30/2026" and parsed["receipt_total"] is None
    assert any("total" in w.lower() for w in parsed["warnings"])


def test_vat_code_glued_to_price():
    assert [a[0] for a in find_amounts("2 CSFC LRT @199 398.00V")] == [398.00]
    assert [a[0] for a in find_amounts("BOTTLED WATER 0.00VE")] == [0.00]
    assert find_amounts("CODE 12.00Vanilla") == []
    parsed = parse_receipt(lines("TOLAK ANGIN CARE ESS", "30 ML @ P100.00 P100.00 E", "AMOUNT TO PAY P100.00"))
    assert parsed["items"][0]["Item"] == "TOLAK ANGIN CARE ESS 30 ML"


def test_senior_receipt_reconciles():
    parsed = parse_receipt(lines("2 CSFC LRT @199 398.00V", "4 Item(s) 398.00", "Sales Senior Citizen 398.00",
                                 "Less 12% VAT 42.64", "Sales without VAT 355.36", "Less SENIOR DISC 71.07",
                                 "TOTAL DUE 284.29", "VAT-Exempt Sales 355.36"))
    assert [i["Line Total"] for i in parsed["items"]] == [398.00]
    assert parsed["discount"] == 113.71 and parsed["receipt_total"] == 284.29
    assert reconcile(398.00, parsed["receipt_total"], parsed["discount"])["status"] == "matched"


def test_less_vat_then_add_vat_cancels():
    parsed = parse_receipt(lines("BREAD 82.00", "Promo Discount -5.00", "SUBTOTAL 77.00", "Less 12% VAT 8.25",
                                 "Less 5% SC 3.48", "Add 12% VAT 8.25", "TOTAL 73.52"))
    assert parsed["discount"] == 8.48


def test_footer_below_total_is_ignored():
    parsed = parse_receipt(lines("RICE 76.00", "Total 76.00", "Senior Disc. 5% -3.80", "Total 72.20", "Cash 100.00",
                                 "No. of Items: 1.00", "GROSS SALES 76.00", "TOTAL SC DISC : 3.80",
                                 "Amount Due 72.20", "Card Beginning Balance 2,500.00"))
    assert [i["Item"] for i in parsed["items"]] == ["RICE"]
    assert parsed["discount"] == 3.80 and parsed["receipt_total"] == 72.20


def test_more_total_keywords():
    assert parse_receipt(lines("BREAD 85.00", "Discount 14.45", "Total inc VAT Php70.55"))["receipt_total"] == 70.55
    parsed = parse_receipt(lines("8 @ P50.00 P400.00 V", "AMOUNT TO PAY P400.00", "Total number of items sold = 8",
                                 "TOTAL 357.14 42.86"))
    assert parsed["receipt_total"] == 400.00
    assert parse_receipt(lines("SALE AMOUNT \u20b1474.81"))["receipt_total"] == 474.81


def test_vat_code_item_and_unit_detail_rows():
    parsed = parse_receipt(lines("SUPERMARKET", "1.145 X 195.00", "SMB HOTDOG 223.28", "(V) MAYA HOTCAKE MIX 69.50",
                                 "Total 292.78"))
    assert [i["Item"] for i in parsed["items"]] == ["SMB HOTDOG", "(V) MAYA HOTCAKE MIX"]
