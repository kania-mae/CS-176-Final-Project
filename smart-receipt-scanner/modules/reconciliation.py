"""Check that the extracted line items add up to the receipt total.

BIR/Philippine receipts print VAT-inclusive prices, so VAT must NOT be added on top.
Only discounts (Senior/PWD, promos) and service charges move the total away from the item sum.
"""


def reconcile(computed_total: float, receipt_total, discount: float = 0.0,
              service_charge: float = 0.0, tolerance: float = 0.02) -> dict:
    """Compare the sum of line totals with the receipt total.

    Returns a dict with status ('matched' | 'mismatch' | 'missing_total'), difference
    (receipt_total - expected_total), expected_total, basis (which formula matched),
    hint (a likely explanation for a mismatch) and needs_review.
    """
    computed = round(float(computed_total), 2)
    discount, service_charge = abs(round(float(discount or 0.0), 2)), abs(round(float(service_charge or 0.0), 2))
    if receipt_total is None:
        return {"status": "missing_total", "difference": None, "expected_total": None, "basis": None,
                "hint": "No final total was detected; enter the verified total to reconcile.", "needs_review": True}
    total = round(float(receipt_total), 2)

    variants = [("items only", computed)]
    if discount:
        variants.append(("items - discount", round(computed - discount, 2)))
    if service_charge:
        variants.append(("items + service charge", round(computed + service_charge, 2)))
    if discount and service_charge:
        variants.append(("items - discount + service charge", round(computed - discount + service_charge, 2)))
    full = round(computed - discount + service_charge, 2)

    # Prefer the formula that uses every adjustment found on the receipt, then looser ones.
    for label, value in reversed(variants):
        if abs(total - value) <= tolerance:
            return {"status": "matched", "difference": round(total - value, 2), "expected_total": value,
                    "basis": label, "hint": "", "needs_review": False}

    difference = round(total - full, 2)
    return {"status": "mismatch", "difference": difference, "expected_total": full, "basis": None,
            "hint": _explain(computed, total, discount, service_charge, difference), "needs_review": True}


def _explain(computed, total, discount, service_charge, difference) -> str:
    if computed <= 0:
        return "No item amounts were extracted."
    tol = max(0.05, 0.002 * computed)
    if not service_charge and difference > 0 and abs(difference - 0.10 * computed) <= tol:
        return "The gap is about 10% of the items: a service charge may be missing from the extraction."
    if not discount and abs(total - computed / 1.12 * 0.80) <= max(tol, 0.5):
        return "The total matches a Senior/PWD discount (VAT-exempt price x 80%); add the discount amount."
    if abs(total - computed * 1.12) <= max(tol, 0.5):
        return "The total is about items x 1.12. BIR prices are already VAT-inclusive, so the item prices may be VAT-exclusive or misread."
    if difference < 0:
        return "The total is lower than the items: a discount, a voided line, or an over-read price."
    return "The total is higher than the items: a missed item row, an under-read price, or a charge not extracted."
