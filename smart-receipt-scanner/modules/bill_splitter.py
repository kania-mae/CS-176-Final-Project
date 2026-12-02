"""Group bill splitting in whole centavos so the shares always add up exactly."""


def _cents(amount: float) -> int:
    return int(round(float(amount) * 100))


def split_cents(total_cents: int, weights) -> list:
    """Split an integer amount proportionally to `weights` using largest remainders (sum is exact)."""
    n = len(weights)
    if n == 0:
        return []
    sign = -1 if total_cents < 0 else 1
    total = abs(total_cents)
    weight_sum = float(sum(weights))
    if weight_sum <= 0:
        weights, weight_sum = [1.0] * n, float(n)
    raw = [total * w / weight_sum for w in weights]
    shares = [int(r) for r in raw]
    leftover = total - sum(shares)
    for i in sorted(range(n), key=lambda i: raw[i] - shares[i], reverse=True)[:leftover]:
        shares[i] += 1
    return [sign * s for s in shares]


def split_bill(items, members, assignments, extras: float = 0.0, payer=None,
               total_paid=None, unassigned_to_everyone: bool = False) -> dict:
    """Compute what each member owes and who should pay whom.

    items:        list of {"name", "line_total"}
    members:      list of names
    assignments:  {item_index: [member, ...]} - an item is shared equally by its members
    extras:       signed amount spread in proportion to each member's item subtotal
                  (service charge positive, discount negative; equal split if nobody has items)
    payer:        member who paid the bill (None = no settlement computed)
    total_paid:   what the payer paid; defaults to items + extras
    unassigned_to_everyone: share items nobody claimed equally among all members
    """
    members = [m for m in members if m]
    if not members:
        raise ValueError("Add at least one member.")
    base = {m: 0 for m in members}
    unassigned = []
    for index, item in enumerate(items):
        chosen = [m for m in assignments.get(index, []) if m in base]
        if not chosen:
            if unassigned_to_everyone:
                chosen = list(members)
            else:
                unassigned.append(index)
                continue
        for member, share in zip(chosen, split_cents(_cents(item["line_total"]), [1] * len(chosen))):
            base[member] += share

    extra_shares = dict(zip(members, split_cents(_cents(extras), [base[m] for m in members])))
    owed = {m: base[m] + extra_shares[m] for m in members}
    split_total = sum(owed.values())
    paid_cents = _cents(total_paid) if total_paid is not None else split_total
    paid = {m: (paid_cents if m == payer else 0) for m in members}
    balances = {m: paid[m] - owed[m] for m in members}  # + is owed money, - owes money

    settlements = []
    debtors = sorted([[m, -b] for m, b in balances.items() if b < 0], key=lambda x: -x[1])
    creditors = sorted([[m, b] for m, b in balances.items() if b > 0], key=lambda x: -x[1])
    i = j = 0
    while payer is not None and i < len(debtors) and j < len(creditors):
        amount = min(debtors[i][1], creditors[j][1])
        if amount > 0:
            settlements.append({"from": debtors[i][0], "to": creditors[j][0], "amount": amount / 100})
        debtors[i][1] -= amount
        creditors[j][1] -= amount
        if debtors[i][1] == 0:
            i += 1
        if creditors[j][1] == 0:
            j += 1

    return {"items_subtotal": {m: base[m] / 100 for m in members},
            "extras_share": {m: extra_shares[m] / 100 for m in members},
            "owed": {m: owed[m] / 100 for m in members},
            "paid": {m: paid[m] / 100 for m in members},
            "balances": {m: balances[m] / 100 for m in members},
            "settlements": settlements, "unassigned": unassigned, "split_total": split_total / 100}
