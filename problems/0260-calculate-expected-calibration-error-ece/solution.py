import numpy as np


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n_samples = len(y_true)

    if n_samples == 0:
        return 0.0

    # Equal-width bin edges from 0.0 to 1.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower, upper = bin_edges[i], bin_edges[i + 1]

        # First bin includes both endpoints [0, 1/n_bins]; others use (lower, upper]
        if i == 0:
            in_bin = (y_prob >= lower) & (y_prob <= upper)
        else:
            in_bin = (y_prob > lower) & (y_prob <= upper)

        bin_count = np.sum(in_bin)
        if bin_count > 0:
            bin_conf = np.mean(y_prob[in_bin])
            bin_acc = np.mean(y_true[in_bin])
            weight = bin_count / n_samples
            ece += weight * abs(bin_acc - bin_conf)

    return float(round(ece, 3))