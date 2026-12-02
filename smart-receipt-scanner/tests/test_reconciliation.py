from modules.reconciliation import reconcile


def test_matching_total():
    assert reconcile(100.00, 100.00)["status"] == "matched"


def test_mismatch():
    result = reconcile(100.00, 120.00)
    assert result["status"] == "mismatch"
    assert result["difference"] == 20.00
    assert result["needs_review"]


def test_missing_total():
    assert reconcile(100.00, None)["status"] == "missing_total"


def test_service_charge_explains_total():
    result = reconcile(1000.00, 1100.00, service_charge=100.00)
    assert result["status"] == "matched"
    assert result["basis"] == "items + service charge"


def test_discount_explains_total():
    assert reconcile(500.00, 400.00, discount=100.00)["status"] == "matched"


def test_vat_is_not_added_on_top():
    # BIR prices are VAT-inclusive: items 112 with total 112 reconcile; 112 vs 125.44 does not.
    assert reconcile(112.00, 112.00)["status"] == "matched"
    assert reconcile(112.00, 125.44)["status"] == "mismatch"


def test_hint_for_missing_service_charge():
    assert "service charge" in reconcile(1000.00, 1100.00)["hint"]


def test_hint_for_senior_discount():
    items = 560.00
    total = round(items / 1.12 * 0.80, 2)
    assert "Senior" in reconcile(items, total)["hint"]
