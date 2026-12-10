"""Application tests use synthetic inputs and the approved frozen estimators only."""

import csv
import hashlib
import io
from pathlib import Path

import joblib
import numpy as np
import pytest
from scipy.sparse import issparse
from streamlit.testing.v1 import AppTest

from app.batch import export_csv, process_batch
from app.frozen_models import BINARY, DIRECT, Predictor, load_checked_model, load_models
from app.prediction import predict, sparse_features
from app.protein_input import InvalidInput, Record, prepare, read_batch, read_single
from kmer_encoder import VOCABULARY, encode_protein, normalized_values

ROOT = Path(__file__).resolve().parents[1]


class FixedScores:
    n_features_in_ = 8000

    def __init__(self, classes, scores):
        self.classes_ = np.array(classes)
        self.values = np.array(scores, dtype=float)

    def predict_proba(self, matrix):
        assert issparse(matrix)
        return np.tile(self.values, (matrix.shape[0], 1))


def direct_model(arg_score=.16):
    return Predictor(FixedScores([2, 0, 1], [arg_score / 2, arg_score / 2, 1 - arg_score]),
                     {"decision": "aggregate_threshold", "threshold": .16}, ("a", "non_ARG", "b"), 1)


def test_read_plain_and_single_fasta():
    for text in (" acd\tE\n", ">id additional description\n acd\tE\n"):
        assert prepare(read_single(text)).encoded == encode_protein("ACDE")
    assert read_single(">id comment\nACDE").identifier == "id"


def test_batch_accepts_multiple_and_rejects_duplicate_ids():
    records = read_batch(b">one\nACDE\n\n>two\nFFF\n")
    assert [r.identifier for r in records] == ["one", "two"]
    with pytest.raises(InvalidInput, match="one FASTA record"):
        read_single(">one\nACD\n>two\nFFF")
    with pytest.raises(InvalidInput, match="Duplicate"):
        read_batch(b">one\nACD\n>one\nFFF")
    with pytest.raises(InvalidInput, match="at most 100"):
        read_batch("".join(f">record{i}\nAAA\n" for i in range(101)))


@pytest.mark.parametrize(("text", "message"), [
    ("", "nonempty"), ("\n \t", "nonempty"), ("AX", "At least three"), ("AXBX", "No valid"),
    ("ACD-FFF", "Invalid"), ("AAC*TT", "Invalid"), ("ÆBCD", "ASCII"),
    ("A" * 10_001, "10,000"), ("A" * (256 * 1024 + 1), "256 KiB"),
    (">\nACDEF", "printable identifier"), (">id\n", "empty"),
])
def test_reject_inappropriate_inputs(text, message):
    with pytest.raises(InvalidInput, match=message):
        prepare(read_single(text))


def test_nonstandard_sites_preserved_and_csr_matches_phase04():
    protein = prepare(read_single("acdXefg"))
    manual = encode_protein("ACDXEFG")
    assert protein.encoded == manual
    assert (manual.length, manual.possible, manual.valid, manual.skipped) == (7, 5, 2, 3)
    assert "X preserved" in protein.warnings[0]
    matrix = sparse_features([protein])
    assert matrix.shape == (1, len(VOCABULARY)) and matrix.format == "csr" and matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix.indices, list(manual.counts))
    np.testing.assert_array_equal(matrix.data, np.asarray(list(normalized_values(manual)), dtype=np.float32))


def test_approved_comparators_and_class_column_alignment():
    features = sparse_features([prepare(Record("synthetic", "ACDE"))])
    at_tie = predict(direct_model(), features)[0]
    assert at_tie.arg_score == .16 and at_tie.status == "non-ARG" and at_tie.category is None
    above = predict(direct_model(.20), features)[0]
    assert above.category == "a" and above.scores == {"a": .10, "non_ARG": .80, "b": .10}
    binary = Predictor(FixedScores([1, 0], [.28, .72]), {"decision": "binary_threshold", "threshold": .28},
                       ("non_ARG", "ARG"), 0)
    assert predict(binary, features)[0].status == "non-ARG"


def test_corrupt_model_stops_before_unpickle(tmp_path, monkeypatch):
    artifact = tmp_path / "model.joblib"
    joblib.dump(FixedScores([0, 1], [.72, .28]), artifact)
    contents = artifact.read_bytes()
    metadata = {"path": artifact.name, "sha256": hashlib.sha256(contents).hexdigest(), "bytes": len(contents)}
    assert load_checked_model(tmp_path, metadata, 2).n_features_in_ == 8000
    artifact.write_bytes(contents + b"tampered")
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Opened model without verified checksum"))
    with pytest.raises(ValueError, match="SHA-256"):
        load_checked_model(tmp_path, metadata, 2)


def test_output_format_includes_rejected_rows_and_neutralizes_formula_identifiers():
    rows = process_batch(b">=example\nACDE\n>short\nX\n>mixed\nACDXEFG", direct_model(.20))
    assert [row["processing_status"] for row in rows] == ["Scored", "Rejected", "Scored"]
    assert rows[1]["arg_score"] is None and "three residues" in rows[1]["input_quality"]
    assert "3 windows skipped" in rows[2]["input_quality"]
    exported = list(csv.DictReader(io.StringIO(export_csv(rows))))
    assert exported[0]["sequence_id"] == "'=example"
    assert exported[0]["category"] == "a"
    assert exported[1]["arg_score"] == ""


@pytest.mark.skipif(not (ROOT / "models/phase05/xgboost.joblib").is_file(), reason="Frozen models remain local")
def test_real_application_startup_and_synthetic_paths():
    models = load_models()
    assert models[DIRECT].policy["threshold"] == .16 and models[BINARY].policy["threshold"] == .28
    app = AppTest.from_file(ROOT / "app/streamlit_app.py").run()
    assert not app.exception and not app.error
    app.radio[0].set_value("Single protein").run()
    app.button(key="single_example").click().run()
    app.button(key="single_submit").click().run()
    assert not app.exception and any(item.label == "Combined ARG score" for item in app.metric)
    app.text_area[0].input("XXXX").run()
    app.button(key="single_submit").click().run()
    assert app.error[0].value.startswith("No valid")
    app.radio[0].set_value("Batch prediction").run()
    app.file_uploader[0].set_value(("synthetic.fasta", b">a\nACDEF\n>b\nAX\n", "text/plain")).run()
    app.button[0].click().run()
    assert not app.exception and app.dataframe[0].value["processing_status"].tolist() == ["Scored", "Rejected"]
    app.radio[0].set_value("Model comparison").run()
    app.button(key="compare_example").click().run()
    app.button(key="compare_submit").click().run()
    assert not app.exception and len(app.metric) == 2
    app.radio[0].set_value("Research results").run()
    assert not app.exception and len(app.dataframe) >= 4
