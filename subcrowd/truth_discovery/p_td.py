"""P-TD: Proximity-based Truth Discovery (categorical / one-coin variant).

Implements the P-TD algorithm of Meir, Cohensius, Ben-Porat & Xia,
"Frustratingly Easy Truth Discovery" (AAAI 2023, arXiv:1905.00629), in the
CATEGORICAL (multi-label one-coin) instantiation: the "P-TD_AK (categorical)"
column of Meir et al.'s implementation table, whose fault estimate comes from
Corollary 11 and whose weights are the optimal weighted-plurality weights of
Grofman/Ben-Yashar. Everything is unsupervised - the ground truth is never used.

Notation (n workers, m items, k label classes):

  d(i, i')   normalized Hamming distance = fraction of co-labelled items on
             which workers i and i' disagree.                    (Cor. 10 / 11)

  pi_i       average pairwise distance ("disparity") of worker i:
                 pi_i = 1/(n-1) * sum_{i' != i} d(i, i')                (Eq. 2)

  mu_bar     half the mean disparity - an estimate of the mean fault:
                 mu_bar = 1/(2n) * sum_i pi_i           (impl. table, Step 2)

  f_i        estimated fault of worker i = her one-coin ERROR PROBABILITY,
             obtained by inverting the categorical Anna-Karenina relation
                 E[pi_i] = mu + (1 - k/(k-1) * mu) * f_i               (Cor. 11)
             =>  f_i = (pi_i - mu_bar) / (1 - k/(k-1) * mu_bar)
                                                          (impl. table, Step 2)

  w_i        optimal weighted-plurality weight for the one-coin model:
                 w_i = log( (1 - f_i)(k - 1) / f_i )      (impl. table, Step 3)
             Negative weights (worse-than-random workers) are set to 0, exactly
             as Meir et al.'s own implementation does ("we did not allow negative
             weights and replaced them with 0").

  z_hat      per item: the label with the greatest total weight
             (weighted plurality vote).

Implementation notes:
  * distances use co-labelled items only, so missing labels (NaN) are handled;
  * multiclass-safe (Hamming via `!=`);
  * the categorical fault/weight formulas (Cor. 11), not the real-valued
    f_i = pi_i - n/(n-1) mu_bar,  w_i = 1/f_i;
  * negative weights are zeroed, as by Meir et al.;
  * predictions are a pandas Series indexed by question id, so P-TD can also
    serve as a pseudo-truth estimator.
"""

import numpy as np
import pandas as pd

# Keeps an estimated error probability strictly inside (0, 1) so the log-odds
# weight and its division stay finite for near-perfect / near-random workers.
EPS = 1e-9


class PTD:
    """Proximity-based Truth Discovery, categorical (Corollary 11) variant.

    Parameters
    ----------
    n_workers, n_questions : int
        Dimensions of the workers x items answer matrix.
    n_labels : int
        Number of distinct label classes k (2 for a binary yes/no task).
    verbose : bool
        Print intermediate fault/weight diagnostics (off by default).
    """

    def __init__(self, n_workers, n_questions, n_labels, verbose=False):
        if n_workers < 2:
            raise ValueError("P-TD needs at least 2 workers to compare.")
        if n_labels < 2:
            raise ValueError("P-TD needs at least 2 label classes.")
        self.n_workers = n_workers
        self.n_questions = n_questions
        self.n_labels = n_labels
        self.verbose = verbose

        # All populated by fit(); named after Meir et al.'s symbols.
        self.distance = None                # d(i, i')
        self.disparity = None               # pi_i
        self.population_mean_fault = None    # mu_bar
        self.fault = None                   # f_i  (error probability)
        self.worker_weight = None           # w_i
        self.scores = None                  # per-item weighted vote mass
        self.pseudo_truths = None           # per-item argmax label
        self._items = None                  # item ids, for the output Series

    def fit(self, dataframe):
        """Fit on a workers x items matrix (labels 0..k-1, NaN = not labelled)."""
        answers = np.asarray(dataframe, dtype=float)          # workers x items
        self._items = (list(dataframe.columns)
                       if hasattr(dataframe, "columns")
                       else list(range(self.n_questions)))
        observed = ~np.isnan(answers)
        n, k = self.n_workers, self.n_labels

        ### STEP 1: normalized Hamming distance over co-labelled items (Cor. 11)
        self.distance = np.full((n, n), np.nan)
        np.fill_diagonal(self.distance, 0.0)
        for i in range(n):
            for j in range(i + 1, n):
                both = observed[i] & observed[j]
                n_common = int(both.sum())
                if n_common == 0:
                    continue                                  # no overlap -> undefined
                disagree = np.count_nonzero(answers[i, both] != answers[j, both])
                d = disagree / n_common
                self.distance[i, j] = self.distance[j, i] = d

        ### STEP 1b: disparity pi_i = mean distance to the other workers (Eq. 2)
        self.disparity = np.zeros(n)
        for i in range(n):
            others = np.delete(self.distance[i], i)           # drop self-distance
            self.disparity[i] = np.nanmean(others) if np.any(~np.isnan(others)) else 0.0

        ### STEP 2: mu_bar and the categorical fault estimate (Cor. 11 / table)
        self.population_mean_fault = self.disparity.mean() / 2.0
        denom = 1.0 - (k / (k - 1)) * self.population_mean_fault
        if abs(denom) < EPS:                                  # mu_bar ~ (k-1)/k: degenerate
            denom = EPS if denom >= 0 else -EPS
        self.fault = (self.disparity - self.population_mean_fault) / denom
        self.fault = np.clip(self.fault, EPS, 1.0 - EPS)      # it's a probability

        ### STEP 3: log-odds weights; drop worse-than-random workers (w < 0 -> 0)
        self.worker_weight = np.log((1.0 - self.fault) * (k - 1) / self.fault)
        self.worker_weight = np.maximum(self.worker_weight, 0.0)

        ### Aggregate: weighted plurality vote per item
        self.scores = np.zeros((self.n_questions, k))
        for i in range(n):
            w = self.worker_weight[i]
            if w == 0.0:
                continue
            for j in range(self.n_questions):
                lab = answers[i, j]
                if not np.isnan(lab):
                    self.scores[j, int(lab)] += w
        self.pseudo_truths = np.argmax(self.scores, axis=1)

        if self.verbose:
            print(f"P-TD (categorical / Cor. 11): {n} workers, "
                  f"{self.n_questions} items, k={k} labels")
            print(f"  mu_bar (mean fault) : {self.population_mean_fault:.4f}")
            print(f"  fault   min/max     : {self.fault.min():.4f} / {self.fault.max():.4f}")
            print(f"  weight  min/max     : {self.worker_weight.min():.4f} / "
                  f"{self.worker_weight.max():.4f}")
            print(f"  workers zeroed (w=0): {int((self.worker_weight == 0).sum())}")
        return self

    def predict(self):
        """Per-item predictions as a pandas Series (item id -> label)."""
        if self.pseudo_truths is None:
            raise RuntimeError("call fit() before predict()")
        return pd.Series(self.pseudo_truths, index=self._items).astype(int)


def p_td(mat, n_labels=2):
    """Run P-TD on a workers x items matrix and return a Series (item -> label).

    `mat` is the workers x questions matrix of truth_discovery.to_matrix (NaN =
    not labelled). The returned Series is indexed by question id.
    """
    return PTD(mat.shape[0], mat.shape[1], n_labels).fit(mat).predict()


def p_td_predict(answer, classes=None):
    """
    P-TD on a questions x workers frame (multi-choice). P-TD itself expects
    workers x questions with labels encoded as 0..k-1.
    """
    answer = answer if isinstance(answer, pd.DataFrame) else pd.DataFrame(answer)
    values = answer.to_numpy(dtype=float)

    if classes is None:
        classes = sorted(np.unique(values[~np.isnan(values)]).astype(int))
    else:
        classes = sorted(int(label) for label in classes)

    encoded = np.full(values.shape, np.nan)
    for encoded_label, original_label in enumerate(classes):
        encoded[values == original_label] = encoded_label

    mat = pd.DataFrame(encoded.T, columns=answer.index)
    prediction = p_td(mat, n_labels=len(classes))

    prediction = prediction.map(
        lambda encoded_label: classes[int(encoded_label)]
    )
    prediction.index = answer.index
    return prediction.astype(int)
