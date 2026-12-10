"""Metrics for fixed-order single-label multiclass classification."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score


def label_order(training_labels, official_categories):
    """Build a deterministic training-derived ordering and verify the release schema."""
    classes = tuple(sorted(set(training_labels)))
    if classes != tuple(sorted(set(official_categories))):
        raise ValueError("Training labels do not match the official categories")
    return classes


def encode_labels(labels, classes):
    index = {label: key for key, label in enumerate(classes)}
    try:
        return np.array([index[label] for label in labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Category not present in training mapping: {exc.args[0]}") from exc


def validated_scores(scores, n_classes):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != n_classes or not len(scores):
        raise ValueError("Invalid multiclass score shape")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probability values must be finite and within [0, 1]")
    if not np.allclose(scores.sum(axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError("Probabilities do not sum to one within tolerance")
    return scores


def ordered_probabilities(model, inputs, n_classes):
    estimator_classes = np.asarray(model.classes_)
    if set(estimator_classes.tolist()) != set(range(n_classes)) or len(estimator_classes) != n_classes:
        raise ValueError("Estimator classes differ from the persisted mapping")
    values = validated_scores(model.predict_proba(inputs), n_classes)
    if values.shape[0] != inputs.shape[0]:
        raise ValueError("Probability rows do not align with input")
    return values[:, np.argsort(estimator_classes)]


def predicted_classes(scores):
    """NumPy argmax selects the first maximum in persisted column order."""
    return np.argmax(scores, axis=1)


def collapse_confusion(matrix, negative):
    matrix = np.asarray(matrix)
    positives = np.arange(len(matrix)) != negative
    tn = int(matrix[negative, negative])
    fp = int(matrix[negative, positives].sum())
    fn = int(matrix[positives, negative].sum())
    wrong_arg = int(matrix[np.ix_(positives, positives)].sum() - matrix.diagonal()[positives].sum())
    tp = int(matrix[np.ix_(positives, positives)].sum())
    return {"label_order": ["non_ARG", "ARG"], "matrix": [[tn, fp], [fn, tp]],
            "arg_to_non_arg": fn, "non_arg_to_arg": fp, "arg_to_wrong_arg": wrong_arg}


def evaluate(labels, scores, classes):
    scores = validated_scores(scores, len(classes))
    labels = np.asarray(labels)
    ids = np.arange(len(classes))
    if labels.shape != (len(scores),) or not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, ids).all():
        raise ValueError("True labels must be aligned integer classes from the mapping")
    predicted = predicted_classes(scores)
    matrix = confusion_matrix(labels, predicted, labels=ids)
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    correct = matrix.diagonal()
    precision = np.divide(correct, predicted_support, out=np.zeros(len(classes)), where=predicted_support != 0)
    recall = np.divide(correct, support, out=np.zeros(len(classes)), where=support != 0)
    f1 = np.divide(2 * correct, support + predicted_support, out=np.zeros(len(classes)),
                   where=support + predicted_support != 0)
    per_class = []
    for idx, category in enumerate(classes):
        actual = labels == idx
        has_both = actual.any() and not actual.all()
        mistakes = matrix[idx].copy()
        mistakes[idx] = 0
        per_class.append({
            "class_index": idx, "category": category, "support": int(support[idx]),
            "correct": int(correct[idx]), "incorrect": int(support[idx] - correct[idx]),
            "predicted_support": int(predicted_support[idx]),
            "precision": float(precision[idx]), "recall": float(recall[idx]), "f1": float(f1[idx]),
            "most_frequent_incorrect_class": classes[int(mistakes.argmax())] if mistakes.any() else None,
            "most_frequent_incorrect_count": int(mistakes.max()),
            "ovr_roc_auc": float(roc_auc_score(actual, scores[:, idx])) if has_both else None,
            "ovr_average_precision": float(average_precision_score(actual, scores[:, idx])) if has_both else None,
        })

    def all_class_average(key):
        values = [row[key] for row in per_class]
        return float(np.mean(values)) if None not in values else None

    return {
        "records": len(labels), "accuracy": float(correct.sum() / len(labels)),
        "balanced_accuracy": float(recall.mean()), "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)), "mcc": float(matthews_corrcoef(labels, predicted)),
        "macro_ovr_roc_auc": all_class_average("ovr_roc_auc"),
        "macro_ovr_average_precision": all_class_average("ovr_average_precision"),
        "log_loss": float(-np.log(np.clip(scores[np.arange(len(labels)), labels], np.finfo(np.float64).eps, 1)).mean()),
        "class_order": list(classes), "confusion_matrix": matrix.tolist(), "per_class": per_class,
    }
