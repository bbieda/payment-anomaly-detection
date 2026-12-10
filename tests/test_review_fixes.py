"""Regression tests for fixes from the code review (one case per fix)."""
import io

import pytest
from fastapi.testclient import TestClient

from anomaly.data import temporal_split
from anomaly.synthetic import make_synthetic
from anomaly.train import train_one
from backend.app.connectors.simulated import SimulatedSource
from backend.app.main import create_app


def _generic_csv(n=200, blank_amount_every=0):
    txs = SimulatedSource("generic_tx", fraud_rate=0.03, seed=1).fetch(n)
    lines = ["timestamp,amount,merchant"]
    for i, t in enumerate(txs):
        amount = "" if blank_amount_every and i % blank_amount_every == 0 else t.amount
        lines.append(f"{t.timestamp.isoformat()},{amount},{t.merchant}")
    return "\n".join(lines).encode()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("review")
    train_one("logreg", temporal_split(make_synthetic(3000, 0.03)), out_dir=d)
    return TestClient(create_app(model_dir=d, database_url=f"sqlite:///{d}/t.db", data_path=str(d / "none.csv")))


def test_profile_name_of_existing_model_is_rejected(client):
    path = client.app.state.store.dir / "logreg.joblib"
    before = path.read_bytes()
    r = client.post("/api/sandbox/profile/train", files={"file": ("h.csv", io.BytesIO(_generic_csv()))},
                    data={"name": "logreg"})
    assert r.status_code == 409 and path.read_bytes() == before


def test_csv_with_blank_amounts_does_not_crash(client):
    r = client.post("/api/sandbox/profile/train", files={"file": ("h.csv", io.BytesIO(_generic_csv()))},
                    data={"name": "blank_amount_profile"})
    assert r.status_code == 200
    up = client.post("/api/sandbox/upload", files={"file": ("u.csv", io.BytesIO(_generic_csv(100, 4)))},
                     data={"model": "blank_amount_profile"})
    assert up.status_code == 200 and up.json()["n"] == 75 and up.json()["n_skipped"] == 25


def test_recent_rejects_negative_limit(client):
    assert client.get("/api/transactions/recent", params={"limit": -1}).status_code == 422


def test_created_at_has_timezone(client):
    client.get("/api/stream/next", params={"model": "logreg", "n": 1})
    ts = client.get("/api/transactions/recent", params={"limit": 1}).json()[0]["created_at"]
    assert ts.endswith("+00:00")


def test_upload_over_limit_returns_413(client):
    from backend.app.routers.sandbox import MAX_UPLOAD
    big = io.BytesIO(b"x" * (MAX_UPLOAD + 1))
    assert client.post("/api/sandbox/upload", files={"file": ("big.csv", big)}).status_code == 413


def test_close_fraud_rates_share_one_replay_stream(tmp_path):
    df = make_synthetic(3000, 0.03)
    df.to_csv(tmp_path / "data.csv", index=False)
    train_one("logreg", temporal_split(df), out_dir=tmp_path)
    c = TestClient(create_app(model_dir=tmp_path, database_url=f"sqlite:///{tmp_path}/t.db",
                              data_path=str(tmp_path / "data.csv")))
    for fr in (0.0501, 0.0502):
        assert c.get("/api/stream/next", params={"source": "replay", "model": "logreg", "fraud_rate": fr}).status_code == 200
    assert len(c.app.state.streams) == 1
