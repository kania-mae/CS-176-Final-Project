from modules.bill_splitter import split_bill, split_cents

ITEMS = [{"name": "Chicken Lauriat", "line_total": 189.0},
         {"name": "Coke Float", "line_total": 118.0},
         {"name": "Halo-Halo", "line_total": 75.0}]
MEMBERS = ["Bernadette", "Anika"]


def test_documented_example():
    result = split_bill(ITEMS, MEMBERS, {0: ["Bernadette"], 1: ["Bernadette", "Anika"], 2: ["Anika"]},
                        payer="Bernadette")
    assert result["owed"] == {"Bernadette": 248.0, "Anika": 134.0}
    assert result["settlements"] == [{"from": "Anika", "to": "Bernadette", "amount": 134.0}]
    assert not result["unassigned"]


def test_extras_are_proportional_and_sum_exactly():
    result = split_bill(ITEMS, MEMBERS, {0: ["Bernadette"], 1: ["Bernadette", "Anika"], 2: ["Anika"]},
                        extras=38.20, payer="Anika")
    assert round(sum(result["owed"].values()), 2) == round(382 + 38.20, 2)
    assert result["owed"]["Bernadette"] > result["owed"]["Anika"]


def test_odd_centavos_never_vanish():
    items = [{"name": "Pizza", "line_total": 100.0}]
    result = split_bill(items, ["A", "B", "C"], {0: ["A", "B", "C"]})
    assert round(sum(result["owed"].values()), 2) == 100.0
    assert sorted(result["owed"].values()) == [33.33, 33.33, 33.34]


def test_negative_extras_discount():
    result = split_bill(ITEMS, MEMBERS, {0: ["Bernadette"], 1: ["Anika"], 2: ["Anika"]}, extras=-38.20)
    assert round(sum(result["owed"].values()), 2) == round(382 - 38.20, 2)


def test_unassigned_items_reported_or_shared():
    result = split_bill(ITEMS, MEMBERS, {0: ["Bernadette"]})
    assert result["unassigned"] == [1, 2]
    shared = split_bill(ITEMS, MEMBERS, {0: ["Bernadette"]}, unassigned_to_everyone=True)
    assert shared["unassigned"] == [] and shared["split_total"] == 382.0


def test_equal_extras_split_when_nobody_has_items():
    assert split_cents(1000, [0, 0]) == [500, 500]


def test_three_way_settlement_is_minimal():
    items = [{"name": "A", "line_total": 90.0}]
    result = split_bill(items, ["X", "Y", "Z"], {0: ["X", "Y", "Z"]}, payer="X")
    assert len(result["settlements"]) == 2
    assert all(s["to"] == "X" and s["amount"] == 30.0 for s in result["settlements"])
