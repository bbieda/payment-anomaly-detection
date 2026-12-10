"""Import własnych transakcji z CSV.

Format A (Kaggle): kolumny Time, V1..V28, Amount, [Class].
Format B (ogólny): kolumny timestamp, amount, opcjonalnie merchant, category, currency, label.
"""
import io
from datetime import datetime, timedelta, timezone

import pandas as pd

from anomaly.data import FEATURES

from .base import Transaction

MAX_ROWS = 50_000


def parse_csv(content: bytes) -> list[Transaction]:
    return parse_csv_with_skipped(content)[0]


def parse_csv_with_skipped(content: bytes) -> tuple[list[Transaction], int]:
    """Like parse_csv, but also returns how many rows were skipped (missing amount, label or timestamp)."""
    try:
        df = pd.read_csv(io.BytesIO(content), nrows=MAX_ROWS)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Nie udało się wczytać CSV: {e}")
    cols = {c.lower(): c for c in df.columns}
    out = []
    if all(f in df.columns for f in FEATURES):
        t0 = datetime(2013, 9, 1, tzinfo=timezone.utc)
        for i, r in enumerate(df.to_dict("records")):
            # rows without amount or label would yield NaN scores / fail on DB insert
            if pd.isna(r["Amount"]) or ("Class" in r and pd.isna(r["Class"])):
                continue
            out.append(Transaction(id=f"csv-{i}", timestamp=t0 + timedelta(seconds=float(r.get("Time", i))),
                                   amount=float(r["Amount"]), features={f: float(r[f]) for f in FEATURES},
                                   label=int(r["Class"]) if "Class" in r else None))
        return _non_empty(out, len(df))
    if "amount" not in cols or not ({"timestamp", "date"} & set(cols)):
        raise ValueError("CSV musi zawierać kolumny 'timestamp' (lub 'date') i 'amount' albo komplet cech Kaggle (V1..V28, Amount).")
    ts_col = cols.get("timestamp") or cols["date"]
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    bad = int(df[ts_col].isna().sum())
    if bad == len(df):
        raise ValueError("Nie udało się odczytać żadnej daty w kolumnie czasu.")
    lab = cols.get("label") or cols.get("is_fraud")
    for i, r in enumerate(df.to_dict("records")):
        if pd.isna(r[ts_col]) or pd.isna(r[cols["amount"]]) or (lab and pd.isna(r[lab])):
            continue
        out.append(Transaction(id=f"csv-{i}", timestamp=r[ts_col].to_pydatetime(), amount=float(r[cols["amount"]]),
                               currency=_text(r.get(cols.get("currency", ""))) or "PLN",
                               merchant=(_text(r[cols["merchant"]]) if "merchant" in cols else None),
                               category=(_text(r[cols["category"]]) if "category" in cols else None),
                               label=int(r[lab]) if lab else None))
    return _non_empty(out, len(df))


def _text(v):
    """str(v), but None for empty cells (avoids the literal text 'nan')."""
    return None if v is None or pd.isna(v) else str(v)


def _non_empty(out, n_rows):
    if not out:
        raise ValueError("Brak poprawnych wierszy w CSV (puste kwoty, etykiety lub daty).")
    return out, n_rows - len(out)
