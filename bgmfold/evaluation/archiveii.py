"""Exact and single-endpoint-shift scores for one RNA over threshold candidates."""

import numpy as np

METRIC_FIELDS = (
    "exact_precision", "exact_recall", "exact_f1",
    "relaxed_precision", "relaxed_recall", "relaxed_f1",
)


def score_thresholds(scores, selected, target, thresholds):
    """Scores of subsets of one greedy matching, with each undirected pair counted once."""
    rows, cols = np.where(np.triu(selected, 1))
    ref_rows, ref_cols = np.where(np.triu(target > 0.5, 1))
    distance = np.abs(rows[:, None] - ref_rows) + np.abs(cols[:, None] - ref_cols)
    pair_scores = scores[rows, cols]
    thresholds = np.asarray(thresholds, dtype=pair_scores.dtype)
    included = pair_scores[:, None] >= thresholds
    n_pred = included.sum(axis=0)
    columns = []
    for tolerance in (0, 1):
        hits = distance <= tolerance
        precision = included[hits.any(axis=1)].sum(axis=0) / np.maximum(n_pred, 1)
        best_reference_scores = np.where(hits, pair_scores[:, None], -np.inf).max(
            axis=0, initial=-np.inf
        )
        recall = (best_reference_scores[:, None] >= thresholds).sum(axis=0) / max(
            len(ref_rows), 1
        )
        total = precision + recall
        f1 = 2 * precision * recall / np.where(total > 0, total, 1)
        columns.extend((precision, recall, f1))
    return np.stack(columns, axis=1)


def metric_record(values):
    report = dict(zip(METRIC_FIELDS, map(float, values)))
    report.update({name: report[f"relaxed_{name}"]
                   for name in ("precision", "recall", "f1")})
    return report
