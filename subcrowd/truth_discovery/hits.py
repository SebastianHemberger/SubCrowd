"""HITS-based truth discovery (Kleinberg's hubs & authorities, "Sums" variant).

Adapts Kleinberg's HITS link-analysis algorithm to crowd labels, as popularised
for truth discovery by Pasternack & Roth (2010), "Knowing What to Believe (When
You Already Know Something)". Everything is unsupervised - ground truth is never
used.

The idea is a bipartite graph:

    workers (HUBS)  <-->  candidate answers (AUTHORITIES)

A "candidate answer" (claim) is a pair (item j, label l). Worker i is linked to
claim (j, l) iff worker i answered l on item j. Then, iterating to a fixed point:

    authority(j, l) = sum of hub scores of the workers who asserted (j, l)
    hub(i)          = sum of authority scores of the claims worker i asserted

so a claim is believable when trusted workers assert it, and a worker is trusted
when they assert believable claims. Both score vectors are L2-normalised each
iteration (standard HITS). The predicted label of item j is the label whose
claim carries the greatest authority:

    z_hat(j) = argmax_l authority(j, l).

hits(mat) takes the workers x questions matrix of truth_discovery.to_matrix (NaN =
not labelled) and returns a pandas Series indexed by question id; hits_predict is
the same on a questions x workers frame (multi-choice).
"""

import numpy as np
import pandas as pd

EPS = 1e-12


class HITS:
    """HITS / "Sums" truth discovery over a worker-answer bipartite graph.

    Parameters
    ----------
    n_workers, n_questions : int
        Dimensions of the workers x items answer matrix.
    n_labels : int
        Number of distinct label classes k (2 for a binary yes/no task).
    n_iter : int
        Maximum number of hub/authority update rounds.
    tol : float
        Stop early once the hub vector moves less than this (L2) between rounds.
    verbose : bool
        Print convergence diagnostics (off by default).
    """

    def __init__(self, n_workers, n_questions, n_labels,
                 n_iter=100, tol=1e-8, verbose=False):
        if n_workers < 1:
            raise ValueError("HITS needs at least 1 worker.")
        if n_labels < 2:
            raise ValueError("HITS needs at least 2 label classes.")
        self.n_workers = n_workers
        self.n_questions = n_questions
        self.n_labels = n_labels
        self.n_iter = n_iter
        self.tol = tol
        self.verbose = verbose

        self.hub = None            # trust score per worker
        self.authority = None      # belief score per claim, shape (k, n_questions)
        self.pseudo_truths = None
        self._items = None
        self.n_rounds = 0

    def fit(self, dataframe):
        """Fit on a workers x items matrix (labels 0..k-1, NaN = not labelled)."""
        answers = np.asarray(dataframe, dtype=float)          # workers x items
        self._items = (list(dataframe.columns)
                       if hasattr(dataframe, "columns")
                       else list(range(self.n_questions)))
        observed = ~np.isnan(answers)
        n, k = self.n_workers, self.n_labels

        # asserts[l][i, j] = True iff worker i answered label l on item j.
        asserts = [(answers == l) & observed for l in range(k)]

        hub = np.ones(n)                                      # HITS init
        authority = np.zeros((k, self.n_questions))

        for rnd in range(1, self.n_iter + 1):
            # --- authority update: believed claims come from trusted workers ---
            authority = np.stack([(a * hub[:, None]).sum(axis=0) for a in asserts])
            authority /= (np.linalg.norm(authority) + EPS)

            # --- hub update: trusted workers assert believed claims ---
            new_hub = np.zeros(n)
            for l in range(k):
                new_hub += (asserts[l] * authority[l][None, :]).sum(axis=1)
            new_hub /= (np.linalg.norm(new_hub) + EPS)

            shift = np.linalg.norm(new_hub - hub)
            hub = new_hub
            self.n_rounds = rnd
            if shift < self.tol:
                break

        self.hub = hub
        self.authority = authority
        self.pseudo_truths = np.argmax(authority, axis=0)     # per item, best label

        if self.verbose:
            print(f"HITS: {n} workers, {self.n_questions} items, k={k} labels; "
                  f"converged in {self.n_rounds} rounds (tol={self.tol})")
            print(f"  hub min/max: {self.hub.min():.4f} / {self.hub.max():.4f}")
        return self

    def predict(self):
        """Per-item predictions as a pandas Series (item id -> label)."""
        if self.pseudo_truths is None:
            raise RuntimeError("call fit() before predict()")
        return pd.Series(self.pseudo_truths, index=self._items).astype(int)


def hits(mat, n_labels=2, n_iter=100, tol=1e-8):
    """Run HITS truth discovery on a workers x items matrix; return item -> label.

    `mat` is the workers x questions matrix of truth_discovery.to_matrix (NaN =
    not labelled). The returned Series is indexed by question id.
    """
    return HITS(mat.shape[0], mat.shape[1], n_labels,
                n_iter=n_iter, tol=tol).fit(mat).predict()


def hits_predict(answer, classes=None, n_iter=100, tol=1e-8):
    """
    HITS on a questions x workers frame (multi-choice).

    Parameters
    ----------
    answer : pandas DataFrame or numpy array
        Items x workers matrix.
    classes : sequence of int, optional
        Original class labels.

    Returns
    -------
    pandas Series
        Item-indexed predictions in the original label space.
    """
    answer_df = (
        answer.copy()
        if isinstance(answer, pd.DataFrame)
        else pd.DataFrame(answer)
    )

    values = answer_df.to_numpy(dtype=float)

    if classes is None:
        observed = values[~np.isnan(values)].astype(int)
        class_values = sorted(np.unique(observed).tolist())
    else:
        class_values = sorted(int(label) for label in classes)

    label_to_index = {
        label: index
        for index, label in enumerate(class_values)
    }

    encoded = np.full(values.shape, np.nan, dtype=float)

    for original_label, encoded_label in label_to_index.items():
        encoded[values == original_label] = encoded_label

    # hits() expects workers x items.
    worker_item_matrix = pd.DataFrame(
        encoded.T,
        columns=answer_df.index,
    )

    encoded_prediction = hits(
        worker_item_matrix,
        n_labels=len(class_values),
        n_iter=n_iter,
        tol=tol,
    )

    decoded_prediction = encoded_prediction.map(
        lambda encoded_label: class_values[int(encoded_label)]
    )

    decoded_prediction.index = answer_df.index
    return decoded_prediction.astype(int)
