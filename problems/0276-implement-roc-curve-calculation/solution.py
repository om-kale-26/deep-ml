import numpy as np


def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)

    total_positives = np.sum(y_true_arr == 1)
    total_negatives = np.sum(y_true_arr == 0)

    # Descending unique scores + inf so the first point is always (0.0, 0.0)
    unique_scores = np.unique(y_scores_arr)[::-1]
    thresholds = np.concatenate(([np.inf], unique_scores))

    fpr_list = []
    tpr_list = []

    for thresh in thresholds:
        preds = y_scores_arr >= thresh

        tp = np.sum((preds == 1) & (y_true_arr == 1))
        fp = np.sum((preds == 1) & (y_true_arr == 0))

        # Guard division by zero when all samples belong to one class
        tpr = float(tp / total_positives) if total_positives > 0 else 0.0
        fpr = float(fp / total_negatives) if total_negatives > 0 else 0.0

        tpr_list.append(tpr)
        fpr_list.append(fpr)

    return fpr_list, tpr_list