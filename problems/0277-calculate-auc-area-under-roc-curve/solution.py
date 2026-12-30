import numpy as np


def calculate_auc(y_true, y_scores):
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    total_positives = np.sum(y_true == 1)
    total_negatives = np.sum(y_true == 0)

    # Edge case: all labels belong to the same class
    if total_positives == 0 or total_negatives == 0:
        return 0.0

    # Distinct thresholds in descending order, starting at (0.0, 0.0)
    thresholds = np.unique(y_scores)[::-1]

    fpr_list = [0.0]
    tpr_list = [0.0]

    for thresh in thresholds:
        preds = y_scores >= thresh
        tp = np.sum((preds == 1) & (y_true == 1))
        fp = np.sum((preds == 1) & (y_true == 0))

        fpr_list.append(fp / total_negatives)
        tpr_list.append(tp / total_positives)

    fpr = np.array(fpr_list)
    tpr = np.array(tpr_list)

    # Trapezoidal integration across consecutive (fpr, tpr) points
    auc = np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5)
    return float(auc)