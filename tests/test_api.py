import asyncio
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager

import httpx
import pandas as pd
import pytest

from conftest import make_mini_batch
from ditmos.api import create_app
from ditmos.artifact import load_artifact
from ditmos.config import Settings
from ditmos.services.prediction_service import PredictionService


def _csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _multipart(csv_data: bytes, filename: str = "batch.csv") -> dict:
    return {"file": (filename, csv_data, "text/csv")}


@asynccontextmanager
async def _client(app):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            yield client


def _make_app(artifact_dir, **overrides):
    params = dict(
        artifact_dir=str(artifact_dir),
        max_upload_bytes=5_000_000,
        max_rows=1000,
        max_concurrency=4,
    )
    params.update(overrides)
    return create_app(Settings(**params))


@pytest.mark.asyncio
async def test_health_and_model_info(tiny_artifact_dir):
    app = _make_app(tiny_artifact_dir)
    async with _client(app) as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok", "modelLoaded": True}
        info = await client.get("/model-info")
        assert info.status_code == 200
        body = info.json()
        assert body["schemaVersion"] == "1.0"
        assert "data16" in body["requiredColumns"]
        assert "label" not in body["requiredColumns"]
        assert body["policy"]["type"] == "top_k_budget"
        assert body["policy"]["budget"] == "0.05"
        assert "evaluation" in body["policyMetrics"]
        assert "alertShare" in body["policyMetrics"]["evaluation"]


@pytest.mark.asyncio
async def test_predict_success_csv_and_label_ignored(tiny_artifact_dir):
    batch = make_mini_batch(12, seed=123)
    app = _make_app(tiny_artifact_dir)
    async with _client(app) as client:
        r = await client.post("/predict", files=_multipart(_csv_bytes(batch)))
        assert r.status_code == 200, r.text
        body = r.json()
        preds = body["predictions"]
        assert [p["id"] for p in preds] == batch["id"].tolist()
        assert all(0.0 <= p["score"] <= 1.0 for p in preds)
        assert all(p["alert"] in (0, 1) for p in preds)
        assert sum(p["alert"] for p in preds) == 0  # floor(0.05 * 12) = 0
        assert "validationReport" in body
        assert body["validationReport"]["verdict"] in {
            "accepted",
            "accepted_with_warnings",
        }

        extra = batch.copy()
        extra["label"] = 1
        extra["extra"] = "x"
        r2 = await client.post("/predict", files=_multipart(_csv_bytes(extra)))
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["predictions"] == preds
        codes = {
            (w["code"], w.get("column")) for w in body2["validationReport"]["warnings"]
        }
        assert ("ignored_column", "label") in codes
        assert ("ignored_extra_column", "extra") in codes


@pytest.mark.asyncio
async def test_api_cli_parity(tiny_artifact_dir, tmp_path):
    batch = make_mini_batch(9, seed=321)
    inp = tmp_path / "batch.csv"
    out = tmp_path / "out.csv"
    inp.write_bytes(_csv_bytes(batch))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ditmos",
            "predict",
            "--model-dir",
            str(tiny_artifact_dir),
            "--input",
            str(inp),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    cli_df = pd.read_csv(out, dtype={"id": str})

    app = _make_app(tiny_artifact_dir)
    async with _client(app) as client:
        r = await client.post("/predict", files=_multipart(_csv_bytes(batch)))
        assert r.status_code == 200
        api_preds = r.json()["predictions"]
    assert [p["id"] for p in api_preds] == cli_df["id"].tolist()
    for p, (_, row) in zip(api_preds, cli_df.iterrows()):
        assert p["alert"] == int(row["alert"])
        assert abs(p["score"] - float(row["score"])) < 1e-9


@pytest.mark.asyncio
async def test_api_strict_drift_422_vs_soft_200(tiny_artifact_dir):
    batch = make_mini_batch(8, seed=55)
    batch["flag1"] = "totally_new_category"  # unknown share = 100% > threshold
    app = _make_app(tiny_artifact_dir)
    async with _client(app) as client:
        soft = await client.post("/predict", files=_multipart(_csv_bytes(batch)))
        assert soft.status_code == 200
        assert soft.json()["validationReport"]["verdict"] == "accepted_with_warnings"
        strict = await client.post(
            "/predict", params={"strict": "true"}, files=_multipart(_csv_bytes(batch))
        )
        assert strict.status_code == 422
        detail = strict.json()["detail"]
        assert detail["verdict"] == "rejected"
        assert any(e["code"] == "drift_threshold_exceeded" for e in detail["errors"])


@pytest.mark.asyncio
async def test_api_422_structural_and_400_malformed(tiny_artifact_dir):
    batch = make_mini_batch(5, seed=56)
    app = _make_app(tiny_artifact_dir)
    async with _client(app) as client:
        missing = batch.drop(columns=["data7"])
        r = await client.post("/predict", files=_multipart(_csv_bytes(missing)))
        assert r.status_code == 422
        assert any(e["code"] == "missing_column" for e in r.json()["detail"]["errors"])

        bad_num = batch.astype({"data16": object})
        bad_num.loc[0, "data16"] = "abc"
        r2 = await client.post("/predict", files=_multipart(_csv_bytes(bad_num)))
        assert r2.status_code == 422

        r3 = await client.post("/predict", files=_multipart(b""))
        assert r3.status_code == 400
        r4 = await client.post("/predict", files=_multipart(b"\xff\xfe"))
        assert r4.status_code == 400


@pytest.mark.asyncio
async def test_api_413_size_limit_without_content_length_and_handler_not_called(
    tiny_artifact_dir,
):
    service = PredictionService(load_artifact(tiny_artifact_dir))
    calls = {"n": 0}
    orig = service.predict_payload_sync

    def spy(payload, *, strict, max_rows):
        calls["n"] += 1
        return orig(payload, strict=strict, max_rows=max_rows)

    service.predict_payload_sync = spy  # type: ignore[method-assign]
    app = create_app(
        Settings(artifact_dir=str(tiny_artifact_dir), max_upload_bytes=50),
        service=service,
    )
    batch = make_mini_batch(3, seed=57)
    body = _csv_bytes(batch)
    assert len(body) > 50

    # Build multipart body manually so we can send it without Content-Length and in chunks.
    boundary = "----ditmos-boundary"
    multipart = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="batch.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n"
        ).encode()
        + body
        + f"\r\n--{boundary}--\r\n".encode()
    )

    async def receive():
        # split into chunks and do not send Content-Length
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": multipart, "more_body": False}

    sent = False
    messages = []

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/predict",
        "raw_path": b"/predict",
        "query_string": b"",
        "headers": [
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode())
        ],
        "client": ("test", 123),
        "server": ("test", 80),
    }
    async with app.router.lifespan_context(app):
        await app(scope, receive, send)
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    assert status == 413
    assert calls["n"] == 0


@pytest.mark.asyncio
async def test_api_long_csv_header_returns_400(tiny_artifact_dir):
    app = _make_app(tiny_artifact_dir)
    long_header = ("a" * 131073 + "\n1\n").encode()
    async with _client(app) as client:
        r = await client.post("/predict", files=_multipart(long_header))
        assert r.status_code == 400


@pytest.mark.asyncio
async def test_api_health_responsive_during_response_building(
    tiny_artifact_dir, monkeypatch
):
    from ditmos.handlers.prediction_handler import PredictionHandler

    orig_build = PredictionHandler._build_predict_response
    started = threading.Event()
    release = threading.Event()

    def slow_build(self, report, pred):
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("release event was not set")
        return orig_build(self, report, pred)

    monkeypatch.setattr(PredictionHandler, "_build_predict_response", slow_build)
    app = _make_app(tiny_artifact_dir)
    batch = make_mini_batch(6, seed=61)
    async with _client(app) as client:
        task = asyncio.create_task(
            client.post("/predict", files=_multipart(_csv_bytes(batch)))
        )
        assert await asyncio.to_thread(started.wait, 5)
        t0 = time.perf_counter()
        h = await asyncio.wait_for(client.get("/health"), timeout=1.0)
        elapsed = time.perf_counter() - t0
        assert h.status_code == 200
        assert elapsed < 1.0
        assert not task.done()
        release.set()
        resp = await task
        assert resp.status_code == 200
        assert "predictions" in resp.json()


@pytest.mark.asyncio
async def test_api_413_max_rows(tiny_artifact_dir):
    app = _make_app(tiny_artifact_dir, max_rows=3)
    batch = make_mini_batch(5, seed=58)
    async with _client(app) as client:
        r = await client.post("/predict", files=_multipart(_csv_bytes(batch)))
        assert r.status_code == 413


@pytest.mark.asyncio
async def test_api_model_not_loaded_returns_503(tmp_path):
    app = _make_app(tmp_path / "missing_artifact")
    async with _client(app) as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json()["modelLoaded"] is False
        r = await client.post(
            "/predict", files=_multipart(_csv_bytes(make_mini_batch(2, seed=59)))
        )
        assert r.status_code == 503
        info = await client.get("/model-info")
        assert info.status_code == 503


@pytest.mark.asyncio
async def test_api_health_responsive_during_blocking_predict(tiny_artifact_dir):
    artifact = load_artifact(tiny_artifact_dir)
    service = PredictionService(artifact)
    orig = service.predict_payload_sync
    started = threading.Event()
    release = threading.Event()

    def slow(payload, *, strict, max_rows):
        started.set()
        if not release.wait(timeout=10):
            raise TimeoutError("release event was not set")
        return orig(payload, strict=strict, max_rows=max_rows)

    service.predict_payload_sync = slow  # type: ignore[method-assign]
    app = create_app(Settings(artifact_dir=str(tiny_artifact_dir)), service=service)
    batch = make_mini_batch(6, seed=60)
    async with _client(app) as client:
        task = asyncio.create_task(
            client.post("/predict", files=_multipart(_csv_bytes(batch)))
        )
        assert await asyncio.to_thread(started.wait, 5)
        t0 = time.perf_counter()
        h = await asyncio.wait_for(client.get("/health"), timeout=1.0)
        elapsed = time.perf_counter() - t0
        assert h.status_code == 200
        assert elapsed < 1.0
        assert not task.done()
        release.set()
        resp = await task
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_api_concurrent_requests_real_model(tiny_artifact_dir):
    app = _make_app(tiny_artifact_dir, max_concurrency=2)
    batches = [make_mini_batch(5, seed=600 + i) for i in range(4)]
    async with _client(app) as client:
        responses = await asyncio.gather(
            *[client.post("/predict", files=_multipart(_csv_bytes(b))) for b in batches]
        )
    assert all(r.status_code == 200 for r in responses)
    for r, b in zip(responses, batches):
        assert [p["id"] for p in r.json()["predictions"]] == b["id"].tolist()
