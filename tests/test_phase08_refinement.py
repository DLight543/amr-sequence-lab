"""Regression checks for the small Phase 8 demonstration and upload refinements."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.protein_input import MAX_UPLOAD, read_single

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "app/demo"
needs_training_demo = pytest.mark.skipif(
    not (DEMO / "training-arg.fasta").is_file(), reason="Optional licensed training demonstration omitted"
)


@needs_training_demo
def test_training_example_source_and_label():
    origin = json.loads((DEMO / "training-provenance.json").read_text())
    record = read_single((DEMO / "training-arg.fasta").read_text())
    assert (record.identifier, len(record.sequence)) == (origin["canonical_id"], origin["sequence_length"])
    assert origin["source_partition"] == "train" and origin["original_annotation"]["bin"] == 1
    prediction = origin["frozen_predictions"]["multiclass_xgboost_selected"]
    assert prediction["status"] == "ARG" and prediction["category"] == origin["original_annotation"]["class"]


@pytest.mark.skipif(not (ROOT / "models/phase05/xgboost.joblib").is_file(), reason="Frozen models remain local")
@needs_training_demo
def test_training_example_and_oversized_upload_in_ui():
    app = AppTest.from_file(ROOT / "app/streamlit_app.py").run()
    app.radio[0].set_value("Single protein").run()
    app.button(key="single_training").click().run()
    assert "does not provide independent evaluation" in app.info[0].value
    app.button(key="single_submit").click().run()
    assert not app.exception and any(item.label == "Predicted status" and item.value == "ARG" for item in app.metric)
    app.button(key="single_example").click().run()
    assert not app.metric
    app.radio[0].set_value("Batch prediction").run()
    assert "256 KiB maximum" in app.file_uploader[0].label
    app.file_uploader[0].set_value(("large.fasta", b"A" * (MAX_UPLOAD + 1), "text/plain")).run()
    assert "256 KiB limit" in app.error[0].value and app.button[0].disabled
