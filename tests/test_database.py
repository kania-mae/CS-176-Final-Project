from modules import database as db


def test_save_list_and_delete(tmp_path):
    path = tmp_path / "t.db"
    db.init_db(path)
    items = [{"name": "Coke", "quantity": 2, "unit_price": 59.0, "line_total": 118.0},
             {"name": "Halo-Halo", "quantity": 1, "unit_price": 75.0, "line_total": 75.0}]
    rid = db.save_receipt(items, merchant="Chowking", total=193.0, status="matched", path=path)
    receipts = db.list_receipts(path)
    assert receipts[0]["merchant"] == "Chowking" and receipts[0]["items_total"] == 193.0
    assert [i["name"] for i in db.get_items(rid, path)] == ["Coke", "Halo-Halo"]
    db.delete_receipt(rid, path)
    assert db.list_receipts(path) == [] and db.get_items(rid, path) == []
