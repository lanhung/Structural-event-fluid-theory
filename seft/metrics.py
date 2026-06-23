"""seft.metrics — quantitative evaluation protocol (M1-M7 estimators)."""
import numpy as np


def eps_rec(u, u_hat):
    """M1: reconstruction fidelity (relative L2)."""
    return float(np.linalg.norm(u - u_hat) / np.linalg.norm(u))


def auroc(scores, labels):
    """Area under the ROC curve via the rank statistic.

    labels: boolean array (True = positive class); scores: higher = more
    positive.  Ties handled by average ranks.
    """
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(scores)
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + 1 + j + 1)
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) /
                 (n_pos * n_neg))


def f1_score(pred_pos, true_pos):
    """F1 from boolean predicted/true positive masks."""
    pred_pos = np.asarray(pred_pos, bool)
    true_pos = np.asarray(true_pos, bool)
    tp = (pred_pos & true_pos).sum()
    fp = (pred_pos & ~true_pos).sum()
    fn = (~pred_pos & true_pos).sum()
    if tp == 0:
        return 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return float(2 * p * r / (p + r))


def roc_curve(scores, labels, n=101):
    """Coarse ROC curve (FPR, TPR) by threshold sweep."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, bool)
    thr = np.quantile(scores, np.linspace(1, 0, n))
    fpr, tpr = [], []
    for t in thr:
        pred = scores >= t
        tp = (pred & labels).sum(); fn = (~pred & labels).sum()
        fp = (pred & ~labels).sum(); tn = (~pred & ~labels).sum()
        tpr.append(tp / max(tp + fn, 1))
        fpr.append(fp / max(fp + tn, 1))
    return np.array(fpr), np.array(tpr)


def interval_skill(t_obs, band):
    """M7 report: in-band hit, relative band width, midpoint error."""
    lo, hi = band
    mid = 0.5 * (lo + hi)
    return dict(hit=bool(lo <= t_obs <= hi),
                rel_width=float((hi - lo) / mid),
                mid_rel_err=float(abs(t_obs - mid) / t_obs))
