import json
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ditmos.api import create_app
from ditmos.config import Settings
from ditmos.policy import compute_k

GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_PRED = GOLDEN_DIR / "synthetic_predictions.csv"
GOLDEN_BATCH = GOLDEN_DIR / "synthetic_batch.csv"
GOLDEN_META = GOLDEN_DIR / "synthetic_predictions.meta.json"


def _golden_batch() -> pd.DataFrame:
    return pd.read_csv(GOLDEN_BATCH, dtype={"id": str})


def _compare_to_golden(out: pd.DataFrame, golden: pd.DataFrame, budget: str) -> None:
    assert list(out.columns) == ["id", "score", "alert"]
    assert len(out) == len(golden)
    assert out["id"].is_unique
    assert out["id"].tolist() == golden["id"].tolist()
    np.testing.assert_allclose(
        out["score"].to_numpy(dtype=float),
        golden["score"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-6,
    )
    assert out["alert"].astype(int).tolist() == golden["alert"].astype(int).tolist()
    # Независимая проверка Top-K по неокруглённым скорам
    k = compute_k(budget, len(out))
    assert int(out["alert"].sum()) == k
    ranked = sorted(
        range(len(out)),
        key=lambda i: (-float(out.loc[i, "score"]), str(out.loc[i, "id"])),
    )
    expected_ids = {str(out.loc[i, "id"]) for i in ranked[:k]}
    assert set(out.loc[out["alert"] == 1, "id"].astype(str)) == expected_ids


def test_synthetic_golden_meta_present_and_non_degenerate():
    assert GOLDEN_PRED.exists() and GOLDEN_META.exists()
    meta = json.loads(GOLDEN_META.read_text(encoding="utf-8"))
    assert meta["batch_file"] == "synthetic_batch.csv"
    assert meta["train_fixture"] == "make_golden_train(n=800, seed=202)"
    assert meta["model_seed"] == 17
    assert meta["alert_budget"] == "0.05"
    assert meta["schema_version"] == "1.0"
    nd = meta["non_degenerate"]
    assert nd["unique_scores"] >= 5
    assert nd["intermediate_scores"] >= 20
    assert nd["alerts"] == 5
    assert nd["boundary_gap"] > 1e-4


def test_cli_matches_synthetic_golden(golden_artifact_dir, tmp_path):
    golden = pd.read_csv(GOLDEN_PRED, dtype={"id": str})
    batch = _golden_batch()
    inp = tmp_path / "golden_batch.csv"
    out = tmp_path / "golden_out.csv"
    batch.to_csv(inp, index=False)
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "ditmos",
            "predict",
            "--model-dir",
            str(golden_artifact_dir),
            "--input",
            str(inp),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    actual = pd.read_csv(out, dtype={"id": str})
    _compare_to_golden(actual, golden, "0.05")


def test_api_matches_same_synthetic_golden(golden_artifact_dir):
    import asyncio

    golden = pd.read_csv(GOLDEN_PRED, dtype={"id": str})
    batch = _golden_batch()
    app = create_app(Settings(artifact_dir=str(golden_artifact_dir), max_rows=1000))

    async def run():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                r = await client.post(
                    "/predict",
                    files={
                        "file": (
                            "golden_batch.csv",
                            batch.to_csv(index=False).encode(),
                            "text/csv",
                        )
                    },
                )
        assert r.status_code == 200, r.text
        preds = r.json()["predictions"]
        return pd.DataFrame(preds)

    actual = asyncio.run(run())
    _compare_to_golden(actual, golden, "0.05")
