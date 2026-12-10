"""Deterministic validation decision policies and descriptive diagnostics."""

from math import sqrt

import numpy as np

from phase06_metrics import validated_scores


def threshold_grid():
    return range(1, 100)


def choose_threshold(rows):
    return max(rows, key=lambda r: (r["macro_f1"], r["mcc"], -abs(r["threshold_index"] - 50), r["threshold_index"]))


def precision_operating_point(rows, minimum):
    feasible = [r for r in rows if r["tp"] + r["fp"] > 0 and r["precision"] >= minimum]
    return max(feasible, key=lambda r: (r["recall"], r["precision"], r["mcc"],
                                       -abs(r["threshold_index"] - 50), r["threshold_index"]), default=None)


def predict_arg(scores, threshold_index):
    return np.asarray(scores) > threshold_index / 100


def confusion(truth, predicted, n_classes):
    truth, predicted = np.asarray(truth, dtype=int), np.asarray(predicted, dtype=int)
    if (truth.ndim != 1 or truth.shape != predicted.shape or not truth.size
            or np.any((truth < 0) | (truth >= n_classes) | (predicted < 0) | (predicted >= n_classes))):
        raise ValueError("Class vectors must be nonempty, aligned and within the class order")
    return np.bincount(truth * n_classes + predicted, minlength=n_classes**2).reshape(n_classes, n_classes)


def binary_metrics(matrix):
    tn, fp, fn, tp = map(int, np.asarray(matrix).ravel())
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * tp / (2 * tp + fn + fp) if 2 * tp + fn + fp else 0.0
    non_arg_f1 = 2 * tn / (2 * tn + fn + fp) if 2 * tn + fn + fp else 0.0
    denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": (tn + tp) / total, "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": f1, "macro_f1": (f1 + non_arg_f1) / 2,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def class_metrics(matrix):
    diagonal = matrix.diagonal()
    actual, flagged = matrix.sum(axis=1), matrix.sum(axis=0)
    n = int(matrix.sum())
    zeros = np.zeros(len(matrix))
    precision = np.divide(diagonal, flagged, out=zeros.copy(), where=flagged != 0)
    recall = np.divide(diagonal, actual, out=zeros.copy(), where=actual != 0)
    f1 = np.divide(2 * diagonal, actual + flagged, out=zeros.copy(), where=actual + flagged != 0)
    dot = int(actual @ flagged)
    denominator = sqrt((n * n - int(flagged @ flagged)) * (n * n - int(actual @ actual)))
    aggregate = {
        "accuracy": float(diagonal.sum() / n), "balanced_accuracy": float(recall.mean()),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=actual)),
        "mcc": (int(diagonal.sum()) * n - dot) / denominator if denominator else 0.0,
    }
    per_class = [
        {"class_index": j, "support": int(actual[j]), "correct": int(diagonal[j]),
         "precision": float(precision[j]), "recall": float(recall[j]), "f1": float(f1[j])}
        for j in range(len(matrix))
    ]
    return aggregate, per_class


def align_columns(scores, columns, classes):
    if len(columns) != len(classes) or len(set(columns)) != len(columns) or set(columns) != set(classes):
        raise ValueError("Probability columns do not match persisted categories")
    scores = validated_scores(scores, len(classes))
    return scores[:, [columns.index(label) for label in classes]]


def aggregate_arg(scores, non_arg):
    columns = np.arange(scores.shape[1]) != non_arg
    summed = scores[:, columns].sum(axis=1)
    max_difference = float(np.max(np.abs(summed - (1 - scores[:, non_arg]))))
    if max_difference > 2e-6:
        raise ValueError("ARG sum and non-ARG complement disagree")
    best_arg = np.flatnonzero(columns)[np.argmax(scores[:, columns], axis=1)]
    clipped = int(np.count_nonzero((summed < 0) | (summed > 1)))
    return np.clip(summed, 0, 1), best_arg, max_difference, clipped


def conditional_categories(probability_arg, best_arg, non_arg, threshold_index):
    return np.where(predict_arg(probability_arg, threshold_index), best_arg, non_arg)


def transitions(truth, original, changed, non_arg):
    actual_arg = truth != non_arg
    orig_arg, new_arg = original != non_arg, changed != non_arg
    was_correct, now_correct = original == truth, changed == truth
    wrong_arg_before = actual_arg & orig_arg & ~was_correct
    wrong_arg_after = actual_arg & new_arg & ~now_correct
    return {
        "changed_predictions": int(np.sum(original != changed)),
        "recovered_previously_missed_arg": int(np.sum(actual_arg & ~orig_arg & new_arg)),
        "lost_previously_detected_arg": int(np.sum(actual_arg & orig_arg & ~new_arg)),
        "additional_false_arg_flags": int(np.sum(~actual_arg & ~orig_arg & new_arg)),
        "removed_false_arg_flags": int(np.sum(~actual_arg & orig_arg & ~new_arg)),
        "recovered_correct_resistance_category": int(np.sum(actual_arg & ~was_correct & now_correct)),
        "lost_correct_resistance_category": int(np.sum(actual_arg & was_correct & ~now_correct)),
        "introduced_wrong_arg_category": int(np.sum(~wrong_arg_before & wrong_arg_after)),
        "removed_wrong_arg_category": int(np.sum(wrong_arg_before & ~wrong_arg_after)),
        "correct_arg_category_changed_to_wrong_arg": int(np.sum(actual_arg & was_correct & wrong_arg_after)),
    }


def reliability(confidence, outcome):
    confidence, outcome = np.asarray(confidence, dtype=float), np.asarray(outcome, dtype=float)
    if (confidence.ndim != 1 or confidence.shape != outcome.shape or not confidence.size
            or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))
            or not np.isin(outcome, [0, 1]).all()):
        raise ValueError("Invalid confidence or binary outcome for reliability")
    edges = np.arange(11) / 10
    indices = np.minimum(np.searchsorted(edges, confidence, side="right") - 1, 9)
    rows, ece = [], 0.0
    for j in range(10):
        selected = indices == j
        count = int(selected.sum())
        mean_score = float(confidence[selected].mean()) if count else None
        frequency = float(outcome[selected].mean()) if count else None
        if count:
            ece += count / len(confidence) * abs(mean_score - frequency)
        rows.append({"bin_index": j, "lower": float(edges[j]), "upper": float(edges[j+1]), "count": count,
                     "mean_score": mean_score, "observed_fraction": frequency})
    return {"ece": ece, "brier": float(np.mean((confidence - outcome)**2)), "bins": rows}


def multiclass_brier(scores, truth):
    one_hot = np.eye(scores.shape[1])[truth]
    return float(np.mean(np.sum((scores - one_hot)**2, axis=1)))
