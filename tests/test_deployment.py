"""Deployment checks using only frozen local artifacts and approved examples."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.batch import process_batch
from app.frozen_models import BINARY, DIRECT, load_models
from app.prediction import predict, sparse_features
from app.protein_input import MAX_UPLOAD, prepare, read_single

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "app/demo"


def test_frozen_predictions_match_original_app():
    models = load_models()
    expected = json.loads((DEMO / "equivalence-baseline.json").read_text())
    for name, raw in {
        "synthetic-single": (DEMO / "synthetic-single.fasta").read_text(),
        "plain-acd-x": "acdXefg",
        "short-repeated": "ACDACDACD",
    }.items():
        reference = expected[name]
        assert hashlib.sha256(raw.encode()).hexdigest() == reference["input_sha256"]
        protein = prepare(read_single(raw))
        matrix = sparse_features([protein])
        assert [protein.encoded.length, protein.encoded.possible, protein.encoded.valid,
                protein.encoded.skipped] == reference["window_counts"]
        np.testing.assert_array_equal(matrix.indices, reference["feature_indices"])
        np.testing.assert_array_equal(matrix.data, reference["feature_values"])
        for key in (DIRECT, BINARY):
            result = predict(models[key], matrix)[0]
            saved = reference["predictions"][key]
            assert (result.status, result.category, result.threshold) == (
                saved["status"], saved["category"], saved["threshold"]
            )
            assert result.arg_score == saved["arg_score"] and result.scores == saved["scores"]
    assert process_batch((DEMO / "synthetic-batch.fasta").read_bytes(), models[DIRECT]) == expected["batch"]


def test_cloud_entrypoint_and_dashboard_snapshot():
    app = AppTest.from_file(ROOT / "streamlit_app.py").run()
    assert not app.exception and not app.error
    assert any("hosted copy processes submissions remotely" in item.value for item in app.caption)
    app.radio[0].set_value("Research results").run()
    assert not app.exception and len(app.dataframe) >= 4
    snapshot = ROOT / "app/research_snapshot.json"
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == (
        "84f0ba79745387e57d2b52909c908169f7b6cb7ef6f70a533f44caa42e12cabc"
    )


@pytest.mark.skipif(not (DEMO / "training-arg.fasta").is_file(), reason="Optional training demonstration omitted")
def test_training_demonstration_scores_match_saved_provenance():
    models = load_models()
    protein = prepare(read_single((DEMO / "training-arg.fasta").read_text()))
    matrix = sparse_features([protein])
    saved = json.loads((DEMO / "training-provenance.json").read_text())["frozen_predictions"]
    for key in (DIRECT, BINARY):
        result = predict(models[key], matrix)[0]
        assert result.status == saved[key]["status"]
        assert result.category == saved[key]["category"]
        assert result.arg_score == saved[key]["arg_score"]
        assert result.scores == saved[key]["scores"]


def test_cloud_upload_limit_independent_of_optional_example():
    app = AppTest.from_file(ROOT / "streamlit_app.py").run()
    app.radio[0].set_value("Batch prediction").run()
    app.file_uploader[0].set_value(("large.fasta", b"A" * (MAX_UPLOAD + 1), "text/plain")).run()
    assert "256 KiB limit" in app.error[0].value and app.button[0].disabled
