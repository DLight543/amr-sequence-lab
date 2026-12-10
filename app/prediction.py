"""Build sparse inputs with the Phase 4 encoder and apply locked decisions."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from kmer_encoder import VOCABULARY, normalized_values
from phase07c_scoring import apply_policy, ordered_scores


@dataclass(frozen=True)
class Prediction:
    status: str
    category: str | None
    arg_score: float
    scores: dict[str, float]
    threshold: float


def sparse_features(proteins):
    data, indices, indptr = [], [], [0]
    for protein in proteins:
        encoded = protein.encoded
        indices.extend(encoded.counts)
        data.extend(normalized_values(encoded))
        indptr.append(len(data))
    return csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                       np.asarray(indptr, dtype=np.int32)), shape=(len(proteins), len(VOCABULARY)))


def predict(predictor, matrix):
    raw = ordered_scores(predictor.estimator, matrix, range(len(predictor.labels)))
    hard, arg, _ = apply_policy(predictor.policy, raw, predictor.negative_index)
    multiclass = len(predictor.labels) > 2
    return [
        Prediction("ARG" if label != predictor.negative_index else "non-ARG",
                   predictor.labels[label] if multiclass and label != predictor.negative_index else None,
                   float(score), dict(zip(predictor.labels, row.tolist(), strict=True)), predictor.policy["threshold"])
        for label, score, row in zip(hard, arg, raw, strict=True)
    ]


def predict_one(model, protein):
    start = perf_counter()
    prediction = predict(model, sparse_features([protein]))[0]
    return prediction, perf_counter() - start
