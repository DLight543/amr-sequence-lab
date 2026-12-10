"""Frozen Phase 7C decisions, metrics and paired exact-sequence bootstrap."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from phase06_metrics import collapse_confusion, validated_scores
from phase07a_metrics import aggregate_arg, binary_metrics, class_metrics, confusion, multiclass_brier


def ordered_scores(estimator, features, expected_classes):
    """Read one probability matrix and align class columns by fitted class ID."""
    expected = list(expected_classes)
    actual = list(estimator.classes_)
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError("Estimator class IDs differ from the frozen mapping")
    scores = validated_scores(estimator.predict_proba(features), len(expected))
    if len(scores) != features.shape[0]:
        raise ValueError("Estimator scores have the wrong number of rows")
    return scores[:, [actual.index(label) for label in expected]]


def hierarchy_scores(gate, conditional, negative):
    """Place the conditional ARG products and the complement in official order."""
    gate = np.asarray(gate, dtype=np.float64)
    conditional = np.asarray(conditional, dtype=np.float64)
    if conditional.ndim != 2 or gate.shape != (len(conditional),) or not 0 <= negative <= conditional.shape[1]:
        raise ValueError("Misaligned hierarchy scores")
    conditional = validated_scores(conditional, conditional.shape[1])
    joint = np.empty((len(gate), conditional.shape[1] + 1), dtype=np.float64)
    joint[:, negative] = 1 - gate
    joint[:, np.arange(joint.shape[1]) != negative] = gate[:, None] * conditional
    return validated_scores(joint, joint.shape[1])


def apply_policy(config, scores, negative, conditional=None):
    """Return hard labels, ARG scores and, where applicable, full class scores."""
    rule, threshold = config["decision"], config["threshold"]
    if rule == "binary_threshold":
        arg = scores[:, 1]
        return (arg > threshold).astype(int), arg, None
    if rule == "hierarchical_gate":
        arg = scores[:, 1]
        joint = hierarchy_scores(arg, conditional, negative)
        arg_indices = np.flatnonzero(np.arange(joint.shape[1]) != negative)
        category = arg_indices[conditional.argmax(axis=1)]
        return np.where(arg > threshold, category, negative), arg, joint
    if rule not in {"argmax", "aggregate_threshold"}:
        raise ValueError(f"Unsupported locked decision: {rule}")
    arg, category, _, _ = aggregate_arg(scores, negative)
    predicted = scores.argmax(axis=1) if rule == "argmax" else np.where(arg > threshold, category, negative)
    return predicted, arg, scores


def evaluate_binary(truth, predicted, scores):
    counts = confusion(truth, predicted, 2)
    metrics = binary_metrics(counts)
    has_arg = bool(counts[1].sum())
    has_non_arg = bool(counts[0].sum())
    if not (has_arg and has_non_arg):
        metrics["balanced_accuracy"] = None
    if not has_non_arg:
        metrics["specificity"] = None
    metrics.update(
        roc_auc=float(roc_auc_score(truth, scores)) if has_arg and has_non_arg else None,
        average_precision=float(average_precision_score(truth, scores)) if has_arg else None,
        brier=float(np.mean((scores - truth) ** 2)),
        class_order=["non_ARG", "ARG"], confusion_count=counts.tolist(),
    )
    return metrics


def evaluate_multiclass(truth, predicted, scores, arg_scores, classes, negative):
    counts = confusion(truth, predicted, len(classes))
    metrics, per_class = class_metrics(counts)
    normalized = np.divide(counts, counts.sum(axis=1, keepdims=True), out=np.zeros(counts.shape),
                           where=counts.sum(axis=1, keepdims=True) != 0)
    for idx, row in enumerate(per_class):
        actual = truth == idx
        supported = actual.any() and not actual.all()
        row.update(category=classes[idx],
                   ovr_roc_auc=float(roc_auc_score(actual, scores[:, idx])) if supported else None,
                   ovr_average_precision=float(average_precision_score(actual, scores[:, idx])) if supported else None)
    for name in ("ovr_roc_auc", "ovr_average_precision"):
        values = [row[name] for row in per_class]
        metrics[f"macro_{name}"] = float(np.mean(values)) if None not in values else None
    true_scores = scores[np.arange(len(truth)), truth]
    metrics.update(
        log_loss=float(-np.log(np.clip(true_scores, np.finfo(np.float64).eps, 1)).mean()),
        multiclass_brier=multiclass_brier(scores, truth),
        class_order=list(classes), per_class=per_class,
        confusion_count=counts.tolist(), confusion_row_normalized=normalized.tolist(),
        collapsed_binary=evaluate_binary((truth != negative).astype(int), (predicted != negative).astype(int), arg_scores),
        incorrect_arg_category=collapse_confusion(counts, negative)["arg_to_wrong_arg"],
    )
    return metrics


def paired_errors(truth, candidate, reference):
    corrected = int(np.count_nonzero((reference != truth) & (candidate == truth)))
    regressed = int(np.count_nonzero((reference == truth) & (candidate != truth)))
    return {"corrected": corrected, "regressed": regressed, "net_error_change": regressed - corrected,
            "changed_predictions": int(np.count_nonzero(candidate != reference))}


def group_multiplicities(fingerprints, seed, replicates):
    """Give each row its group's draw count, retaining all group members."""
    groups, inverse = np.unique(fingerprints, return_inverse=True)
    count = len(groups)
    if not count or inverse.ndim != 1:
        raise ValueError("Expected nonempty exact sequence group identifiers")
    generator = np.random.Generator(np.random.PCG64(seed))
    for _ in range(replicates):
        drawn = generator.integers(0, count, size=count)
        yield np.bincount(drawn, minlength=count)[inverse]


def grouped_intervals(spec, fingerprints, truths, predictions, point_tasks, class_counts):
    """Evaluate all point intervals and contrasts on the same group draws."""
    point_keys = [(point_tasks[key], key) for key in spec["point_interval_configurations"]]
    contrasts = [tuple(pair) for pair in spec["paired_differences_lhs_minus_rhs"]]
    required = set(point_keys) | {(task, key) for task, lhs, rhs in contrasts for key in (lhs, rhs)}
    coded = {(task, key): truths[task] * class_counts[task] + predictions[task, key] for task, key in sorted(required)}
    metrics = spec["interval_metrics"]
    replications = {key: {metric: [] for metric in metrics} for key in [*point_keys, *contrasts]}
    valid = dict.fromkeys(truths, 0)

    def get_metrics(weights, included):
        values = {}
        for (task, key), codes in coded.items():
            if task not in included:
                continue
            k = class_counts[task]
            counts = np.bincount(codes, weights=weights, minlength=k * k).astype(np.int64).reshape(k, k)
            totals, _ = class_metrics(counts)
            values[task, key] = totals
        return values

    observed = get_metrics(None, truths)
    for weights in group_multiplicities(fingerprints, spec["seed"], spec["replicates"]):
        included = {task for task, truth in truths.items()
                    if np.all(np.bincount(truth, weights=weights, minlength=class_counts[task]) > 0)}
        for task in included:
            valid[task] += 1
        values = get_metrics(weights, included)
        for entry, recorded in replications.items():
            task, lhs, *rhs = entry
            if task not in included:
                continue
            for metric in metrics:
                score = values[task, lhs][metric]
                if rhs:
                    score -= values[task, rhs[0]][metric]
                recorded[metric].append(score)

    rows = []
    for key, recorded in replications.items():
        task, lhs, *rhs = key
        for metric, values in recorded.items():
            if len(values) != valid[task]:
                raise ValueError("Bootstrap admissible draws diverged")
            point = observed[task, lhs][metric] - observed[task, rhs[0]][metric] if rhs else observed[task, lhs][metric]
            limits = (np.quantile(values, spec["quantiles"], method=spec["quantile_method"]).tolist()
                      if len(values) >= spec["minimum_valid_replicates"] else [None, None])
            rows.append({"task": task, "lhs": lhs, "rhs": rhs[0] if rhs else None, "metric": metric,
                         "estimate": point, "lower_95": limits[0], "upper_95": limits[1],
                         "valid_replicates": valid[task], "excluded_replicates": spec["replicates"] - valid[task]})
    return rows
