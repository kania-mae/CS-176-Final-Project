from modules.metrics import cer, edit_distance, match_items, precision_recall, wer


def test_edit_distance_and_cer():
    assert edit_distance("kitten", "sitting") == 3
    assert cer("total 382.00", "total 382.00") == 0
    assert round(cer("abcd", "abxd"), 2) == 0.25


def test_wer():
    assert wer("coke float 118.00", "coke floot 118.00") == 1 / 3


def test_item_matching_uses_fuzzy_name_and_exact_price():
    truth = [{"name": "Chicken Lauriat", "line_total": 189.0}, {"name": "Halo-Halo", "line_total": 75.0}]
    pred = [{"Item": "CHICKEN LAURIAT", "Line Total": 189.0}, {"Item": "HALO HALO", "Line Total": 57.0},
            {"Item": "EXTRA", "Line Total": 10.0}]
    tp, fp, fn = match_items(pred, truth)
    assert (tp, fp, fn) == (1, 2, 1)
    assert precision_recall(tp, fp, fn) == (1 / 3, 1 / 2)
