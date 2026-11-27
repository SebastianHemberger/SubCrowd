"""
The settings of the paper's experiments (Section V-A).

Datasets are named as in Table I. Homogeneous datasets (an option means the same on
every question) are used for accuracy and bias; the heterogeneous exam datasets
(Section V-H) only for accuracy, with the competence filter only.
"""

import numpy as np

from subcrowd import binary, truth_discovery

BINARY = ["Duck", "RTE", "SP", "Product", "Tweet"]
MULTI_CHOICE = ["Music", "Face Sentiment", "Weather Sentiment", "CIFAR-10H"]
HETEROGENEOUS = ["Chinese", "English", "IT", "Medicine", "Pokemon", "Science"]

# the truth discovery approaches; DS and GLAD only work for binary datasets
APPROACHES = {"binary": truth_discovery.BINARY,
              "multi_choice": ["majority_vote", "p_td", "hits"]}
HETEROGENEOUS_APPROACHES = ["majority_vote", "p_td", "hits", "hyper_mv"]

FILTERS = ["none", "competence", "bias", "both"]

# thresholds: binary 0.2 and 0.2 (keep if <=); multi-choice 1/k and 1/k (keep if <)
BINARY_THRESHOLDS = (binary.T_COMPETENCE, binary.T_BIAS)

# Section V-E: the largest binary and multi-choice dataset
EFFICIENCY = {"binary": "Product", "multi_choice": "CIFAR-10H"}
REPEATS = 5               # timed runs per measurement
TIMEOUT = 300.0           # seconds one timed run may take before it is cut off
PREPARE_TIMEOUT = 600.0   # loading the data and the kept workers before the runs

# Section V-F: the pseudo-truth estimators compared, majority vote aggregating
PSEUDO_TRUTHS = ["majority_vote", "p_td", "gold"]

# exp3 (Fig. 6): both thresholds 0.05, 0.10, ..., 1.0 on the binary datasets
THRESHOLD_GRID = np.round(np.linspace(0.05, 1, 20), 3)
# the same sweep for the multi-choice datasets (not in the paper): thresholds
# factor / k^power for both filters
MULTI_CHOICE_FACTORS = (.1, .2, .25, .3, .35, .4, .45, .5, .55, .6, .65, .7,
                        .75, .8, .85, .9, .95, 1., 1.1, 1.25, 1.5, 2., 2.5, 3.)
MULTI_CHOICE_POWERS = (1., 2.)
