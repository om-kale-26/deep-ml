from collections import Counter

def confusion_matrix(data):
    # Count how many times each (y_true, y_pred) pair appears
    counts = Counter(tuple(pair) for pair in data)
    
    # Extract the four counts (Counter returns 0 if a pair is missing)
    tp = counts[(1, 1)]  # y_true = 1, y_pred = 1
    fn = counts[(1, 0)]  # y_true = 1, y_pred = 0
    fp = counts[(0, 1)]  # y_true = 0, y_pred = 1
    tn = counts[(0, 0)]  # y_true = 0, y_pred = 0
    
    # Return as [[TP, FN], [FP, TN]]
    return [[tp, fn], [fp, tn]]