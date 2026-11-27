"""
SubCrowd: towards accurate and unbiased truth discovery.

    framework.py        run(): SubCrowd on any crowd answers (Section IV)
    binary.py           binary datasets: worker scores o, p, c, b; the filters; measures
    multichoice.py      multi-choice datasets: worker scores o_i, c, b; the filters; measures
    truth_discovery/    the truth discovery approaches: MV, DS, GLAD, P-TD, HITS, Hyper-MV
    __main__.py         the command line: python -m subcrowd answers.csv
"""

from subcrowd.framework import Result, run

__all__ = ["Result", "run"]
