"""SQLite history of reviewed receipts."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "outputs" / "receipts.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS receipts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    merchant TEXT,
    receipt_date TEXT,
    total REAL,
    items_total REAL,
    status TEXT,
    engine TEXT,
    config TEXT
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id INTEGER NOT NULL REFERENCES receipts(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    quantity REAL,
    unit_price REAL,
    line_total REAL
);
"""


def _connect(path):
    path = Path(path or DEFAULT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(path=None):
    with closing(_connect(path)) as conn, conn:
        conn.executescript(SCHEMA)


def save_receipt(items, merchant=None, receipt_date=None, total=None, status=None,
                 engine=None, config=None, path=None) -> int:
    """Store a reviewed receipt and its items; returns the new receipt id."""
    items_total = round(sum(float(i["line_total"]) for i in items), 2)
    with closing(_connect(path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO receipts (created_at, merchant, receipt_date, total, items_total, status, engine, config) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), merchant, receipt_date, total, items_total, status, engine, config))
        receipt_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO items (receipt_id, name, quantity, unit_price, line_total) VALUES (?, ?, ?, ?, ?)",
            [(receipt_id, i["name"], i.get("quantity"), i.get("unit_price"), i["line_total"]) for i in items])
    return receipt_id


def list_receipts(path=None):
    with closing(_connect(path)) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM receipts ORDER BY id DESC")]


def get_items(receipt_id, path=None):
    with closing(_connect(path)) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM items WHERE receipt_id = ? ORDER BY id", (receipt_id,))]


def delete_receipt(receipt_id, path=None):
    with closing(_connect(path)) as conn, conn:
        conn.execute("DELETE FROM items WHERE receipt_id = ?", (receipt_id,))
        conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
