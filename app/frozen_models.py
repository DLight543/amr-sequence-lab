"""Verify the original evaluation lock and load only the two frozen primary models."""

import csv
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np

import kmer_encoder
import phase07c_scoring

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path("docs/evidence/phase07c/locked-protocol.json")
PROTOCOL_SHA256 = "cc57d720ecd3af2506152cbe744f3234d871d65517043e921276c9888544bcdf"
ENCODER_SHA256 = "5310df351f9f3eeb275ac2c8e5b2b3e10731d1aca845dc0c0912e3061321e4ea"
SCORING_SHA256 = "e77a47c2a81b2d8e87e373af697bfecf6f766ac1536b36b437e5a3f1ee7826ac"
DIRECT = "multiclass_xgboost_selected"
BINARY = "binary_xgboost_selected"


@dataclass(frozen=True)
class Predictor:
    estimator: Any
    policy: dict
    labels: tuple[str, ...]
    negative_index: int


def verified_stream(stream, *, sha256, size=None):
    actual_size = stream.seek(0, 2)
    stream.seek(0)
    actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_digest != sha256 or (size is not None and actual_size != size):
        raise ValueError("Artifact SHA-256 or byte count differs from the approved value.")
    stream.seek(0)


def trusted_path(root, relative):
    path = root / relative
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Unexpected artifact path: {relative}")
    return path


def read_protocol(root):
    with trusted_path(root, PROTOCOL_PATH).open("rb") as stream:
        verified_stream(stream, sha256=PROTOCOL_SHA256)
        return json.load(stream)


def verify_encoder(root, protocol):
    for module, sha in ((kmer_encoder, ENCODER_SHA256), (phase07c_scoring, SCORING_SHA256)):
        expected = root / "src" / Path(module.__file__).name
        if Path(module.__file__).resolve() != expected:
            raise ValueError("A scientific module was imported from outside the project src directory.")
        with expected.open("rb") as stream:
            verified_stream(stream, sha256=sha)
    feature = protocol["feature"]
    if feature["alphabet"] != kmer_encoder.ALPHABET or feature["k"] != kmer_encoder.K:
        raise ValueError("Encoder alphabet or k differs from the frozen feature definition.")
    record = feature["vocabulary"]
    path = trusted_path(root, record["path"])
    with path.open("rb") as stream:
        verified_stream(stream, sha256=record["sha256"], size=record["bytes"])
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        observed = tuple((int(r["feature_index"]), r["triplet"]) for r in rows)
    if observed != tuple(enumerate(kmer_encoder.VOCABULARY)):
        raise ValueError("Stored vocabulary indices differ from the Phase 4 encoder.")


def load_checked_model(root, expected, n_classes):
    path = trusted_path(root, expected["path"])
    with path.open("rb") as stream:
        verified_stream(stream, sha256=expected["sha256"], size=expected["bytes"])
        estimator = joblib.load(stream)
    if list(np.sort(estimator.classes_)) != list(range(n_classes)):
        raise ValueError("The saved estimator does not use the frozen class IDs.")
    if int(estimator.n_features_in_) != len(kmer_encoder.VOCABULARY):
        raise ValueError("The saved estimator does not match the frozen vocabulary size.")
    return estimator


def load_models(root=ROOT):
    protocol = read_protocol(root)
    verify_encoder(root, protocol)
    for package, expected in protocol["archived_model_package_versions"].items():
        if package == "python":
            # Community Cloud selects a Python minor series and manages patch updates.
            required = tuple(expected.split(".")[:2])
            if platform.python_version_tuple()[:2] != required:
                raise ValueError(f"The deployment requires Python {'.'.join(required)}.")
        else:
            actual = version(package)
            if actual != expected:
                raise ValueError(f"{package} is {actual}. The frozen model environment requires {expected}.")
    direct_labels = tuple(protocol["labels"]["multiclass"])
    binary_labels = tuple(protocol["labels"]["binary"][str(i)] for i in range(2))
    policies = {config["id"]: config for config in protocol["configurations"] if config["role"] == "primary"}
    expected = {
        DIRECT: ("06/xgboost", "aggregate_threshold", 0.16, direct_labels, protocol["labels"]["non_arg_index"]),
        BINARY: ("05/xgboost", "binary_threshold", 0.28, binary_labels, 0),
    }
    models = {}
    for key, (model_key, rule, threshold, labels, negative) in expected.items():
        config = policies[key]
        if (config["model"], config["decision"], config["threshold"], config["stage2"]) != (model_key, rule, threshold, None):
            raise ValueError("A frozen primary model or decision policy differs from the approved configuration.")
        record = protocol["models"][model_key]
        if tuple(record["ordered_probability_labels"]) != labels or labels[negative] != "non_ARG":
            raise ValueError("The frozen model and decision policy disagree on class order.")
        estimator = load_checked_model(root, record["artifact"], len(labels))
        models[key] = Predictor(estimator, config, labels, negative)
    return models
