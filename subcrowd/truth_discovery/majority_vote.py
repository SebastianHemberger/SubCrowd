"""Majority vote: the answer most workers gave.

    binary(mat)            workers x questions matrix of 0/1 labels -> question -> 0/1;
                           a tie goes to 1 ("Yes")
    multi_choice(labels)   questions x workers array, NaN = no answer -> one label per
                           question; a tie goes to the lowest label, -1 where nobody answered
"""

import numpy as np


def binary(mat):
    yes = mat.sum(axis=0)              # count of 1s per question
    n = mat.notna().sum(axis=0)        # answers per question
    return ((yes / n) >= 0.5).astype(int)


def multi_choice(labels, empty_value=-1):
    predictions = np.full(labels.shape[0], empty_value, dtype=int)

    for item, row in enumerate(labels):
        votes = row[~np.isnan(row)].astype(int)
        if len(votes):
            values, counts = np.unique(votes, return_counts=True)
            predictions[item] = values[counts == counts.max()].min()

    return predictions
