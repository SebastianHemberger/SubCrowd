"""Dawid-Skene for binary labels (Dawid & Skene, Applied Statistics 1979).

    dawid_skene(mat)   workers x questions matrix (0/1, NaN = no answer)
                       -> (prediction question -> 0/1, soft truth, worker confusion)

Two steps repeated until stable:
  M-step: given the current guess of each question's truth, estimate every
          worker's confusion matrix by (soft) counting.
  E-step: given those confusion matrices, re-estimate each question's truth.
Initialised from majority vote. A soft truth of exactly 0.5 is predicted as 1.
"""

import numpy as np
import pandas as pd

EPS = 1e-9


def dawid_skene(mat, n_iter=50, tol=1e-6):
    items = list(mat.columns)
    workers = list(mat.index)
    M = mat.to_numpy(dtype=float)              # workers x items, NaN = missing
    obs = ~np.isnan(M)
    W, I = M.shape

    # soft truth T[i] = P(true label = 1), initialised from majority vote
    with np.errstate(invalid="ignore"):
        T = np.nansum(M, axis=0) / np.maximum(obs.sum(axis=0), 1)
    T = np.clip(T, EPS, 1 - EPS)

    alpha = np.zeros(W)   # P(worker says 1 | truth 1)   (sensitivity)
    beta = np.zeros(W)    # P(worker says 0 | truth 0)   (specificity)

    prev = None
    for _ in range(n_iter):
        pi = T.mean()                          # class prior P(truth = 1)

        # ---- M-step: worker reliabilities from soft truth ----
        for w in range(W):
            o = obs[w]
            lab = M[w, o]
            t = T[o]
            alpha[w] = (t * (lab == 1)).sum() / (t.sum() + EPS)
            beta[w] = ((1 - t) * (lab == 0)).sum() / ((1 - t).sum() + EPS)
        np.clip(alpha, EPS, 1 - EPS, out=alpha)
        np.clip(beta, EPS, 1 - EPS, out=beta)

        # ---- E-step: item truth from worker reliabilities (log space) ----
        log1 = np.full(I, np.log(pi + EPS))        # evidence for truth = 1
        log0 = np.full(I, np.log(1 - pi + EPS))    # evidence for truth = 0
        for w in range(W):
            idx = np.where(obs[w])[0]
            lab = M[w, idx]
            log1[idx] += np.where(lab == 1, np.log(alpha[w]), np.log(1 - alpha[w]))
            log0[idx] += np.where(lab == 0, np.log(beta[w]), np.log(1 - beta[w]))
        m = np.maximum(log1, log0)
        T = np.exp(log1 - m) / (np.exp(log1 - m) + np.exp(log0 - m) + EPS)
        T = np.clip(T, EPS, 1 - EPS)

        # convergence check
        ll = float(m.sum() + np.log(np.exp(log1 - m) + np.exp(log0 - m) + EPS).sum())
        if prev is not None and abs(ll - prev) < tol:
            break
        prev = ll

    pred = pd.Series((T >= 0.5).astype(int), index=items)
    conf = {workers[w]: dict(sensitivity=round(float(alpha[w]), 3),
                             specificity=round(float(beta[w]), 3)) for w in range(W)}
    return pred, pd.Series(T, index=items), conf
