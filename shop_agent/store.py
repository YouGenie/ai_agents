"""Правила магазина и операции с SQLite."""

from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3

TODAY = "2026-12-15"
REFUND_FROM = "2026-12-01"
DATA = Path(__file__).resolve().parent.parent / "shop"
STATUS = {"paid": "оплачен", "refunded": "возвращён", "cancelled": "отменён"}


@dataclass
class Result:
    code: str
    text: str
    data: dict | list | None = None

    def for_model(self):
        return {"code": self.code, "message": self.text, "data": self.data}


def open_store(path=":memory:"):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    # The supplied dump inserts certificates before their orders.
    with db:
        db.execute("BEGIN IMMEDIATE")
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'orders'"
        ).fetchone()
        if not exists:
            script = (DATA / "shop.sql").read_text(encoding="utf-8").splitlines()
            statement = ""
            for line in script:
                if line in {"BEGIN TRANSACTION;", "COMMIT;"} or line.startswith("--"):
                    continue
                statement += line + "\n"
                if sqlite3.complete_statement(statement):
                    db.execute(statement)
                    statement = ""
    db.execute("PRAGMA foreign_keys = ON")
    return db


def _orders(db, email, order_id=None, *, include_comments=False):
    if not email:
        return Result("email_required", "Укажите email, который использовали при покупке.")
    fields = "o.id, c.title, c.start_date, o.amount, o.status, o.created_at, o.progress_pct"
    if include_comments:
        fields += ", o.comment"
    orders = db.execute(
        f"""SELECT {fields}
            FROM orders o JOIN customers u ON u.id = o.customer_id
            JOIN courses c ON c.id = o.course_id
            WHERE u.email = ? COLLATE NOCASE AND (? IS NULL OR o.id = ?)
            ORDER BY o.id""",
        (email, order_id, order_id),
    ).fetchall()
    if not orders:
        return Result("not_found", "По указанной почте заказ не найден." if order_id
                      else "По указанной почте заказы не найдены.")
    lines = [
        f"{row['id']} — «{row['title']}», статус: {STATUS[row['status']]}, "
        f"{row['amount']} ₽, дата оплаты: {row['created_at']}, прогресс: {row['progress_pct']}%."
        for row in orders
    ]
    return Result("order" if order_id else "orders", "\n".join(lines), [dict(row) for row in orders])


def get_orders(db, email, order_id=None, *, include_comments=False):
    return _orders(db, email, order_id, include_comments=include_comments)


def action(db, email, kind, order_id, *, commit=False):
    """Check permissions and policy again inside each write transaction."""
    if commit:
        with db:
            db.execute("BEGIN IMMEDIATE")
            return _action(db, email, kind, order_id, commit=True)
    return _action(db, email, kind, order_id, commit=False)


def _action(db, email, kind, order_id, *, commit):
    lookup = _orders(db, email, order_id)
    if lookup.code != "order":
        return lookup
    order = lookup.data[0]
    if kind == "refund":
        return _refund(db, order, commit)
    return _certificate(db, order, commit)


def _refund(db, order, commit):
    order_id = order["id"]
    existing = db.execute(
        "SELECT amount, created_at FROM refunds WHERE order_id = ?", (order_id,)
    ).fetchone()
    if existing:
        return Result("already_refunded", f"Возврат по {order_id} уже оформлен "
                      f"{existing['created_at']} на {existing['amount']} ₽.")
    if order["status"] != "paid":
        return Result("not_paid", f"Возврат по {order_id} недоступен. "
                      f"Статус заказа: {STATUS[order['status']]}.")
    if order["start_date"] <= TODAY and order["created_at"] < REFUND_FROM:
        return Result("too_old", f"Возврат по {order_id} недоступен. Курс уже начался, "
                      "а заказ оплачен раньше 1 декабря 2026 года.")
    if order["start_date"] <= TODAY and order["progress_pct"] >= 30:
        return Result("too_much_progress", f"Возврат по {order_id} недоступен. "
                      "Для начавшегося курса прогресс должен быть меньше 30%.")
    amount = order["amount"]
    if not commit:
        return Result("pending", f"Возврат по {order_id} за «{order['title']}» на {amount} ₽. "
                      "Введите /confirm для подтверждения или /cancel для отмены.")
    db.execute(
        "INSERT INTO refunds(order_id, amount, created_at, reason) VALUES (?, ?, ?, ?)",
        (order_id, amount, TODAY, "по запросу покупателя"),
    )
    db.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (order_id,))
    return Result("refunded", f"Возврат по {order_id} оформлен на {amount} ₽. "
                  "Деньги поступят на карту за 5–10 рабочих дней.")


def _certificate(db, order, commit):
    order_id = order["id"]
    existing = db.execute("SELECT created_at FROM certificates WHERE order_id = ?", (order_id,)).fetchone()
    if existing:
        return Result("already_issued", f"Сертификат по {order_id} уже выдан {existing['created_at']}.")
    if order["status"] != "paid":
        return Result("not_paid", f"Сертификат по {order_id} выдаётся по оплаченному заказу.")
    if order["progress_pct"] < 80:
        return Result("progress_too_low", f"Сертификат по {order_id} доступен от 80% прогресса. "
                      f"Сейчас {order['progress_pct']}%.")
    if not commit:
        return Result("pending", f"Сертификат по {order_id} за «{order['title']}». "
                      "Введите /confirm для подтверждения или /cancel для отмены.")
    db.execute("INSERT INTO certificates(order_id, created_at) VALUES (?, ?)", (order_id, TODAY))
    return Result("issued", f"Сертификат по {order_id} за «{order['title']}» выдан {TODAY}.")


class Documents:
    def __init__(self, db):
        self.db = db
        db.execute("CREATE VIRTUAL TABLE temp.docs USING fts5(title, body, source UNINDEXED)")
        for source in ("rules.md", "courses.md"):
            md = (DATA / source).read_text(encoding="utf-8")
            for section in re.split(r"(?m)(?=^#{1,2} )", md):
                if section.strip():
                    header, _, body = section.partition("\n")
                    db.execute("INSERT INTO docs VALUES (?, ?, ?)", (header.lstrip("# "), body.strip(), source))
        db.commit()

    def search(self, query):
        words = re.findall(r"[^\W_]+", query.casefold())
        stop = {"а", "в", "где", "для", "и", "или", "к", "как", "на", "о", "по", "что", "это", "у"}
        keywords = list(dict.fromkeys(word for word in words if word not in stop))[:16]
        if not keywords:
            return Result("no_documents", "Разделы по этому запросу не найдены.")
        expression = " OR ".join(f'"{word[:-1] if len(word) >= 5 else word}"*' for word in keywords)
        rows = self.db.execute(
            "SELECT title, body, source FROM docs WHERE docs MATCH ? "
            "ORDER BY bm25(docs, 4.0, 1.0, 0) LIMIT 3",
            (expression,),
        ).fetchall()
        return Result("documents", "Найденные разделы", [dict(row) for row in rows]) if rows else Result(
            "no_documents", "Разделы по этому запросу не найдены."
        )
