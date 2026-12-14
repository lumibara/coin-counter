"""
Tests for the markdown report of the metrics.
"""

import numpy as np

from common.coins import DENOMINATIONS
from common.structures import Metrics, Scores
from evaluation.report import to_markdown


def metrics():
    """
    Two 1euro coins right, one 2cent named 1cent, one 5cent missed, one extra 2euro.
    """
    matrix = np.zeros((len(DENOMINATIONS) + 1,) * 2, dtype=np.int64)
    matrix[6, 6] = 2
    matrix[1, 0] = 1
    matrix[2, -1] = 1
    matrix[-1, 7] = 1
    zero = Scores(0.0, 0.0, 0.0)
    per_class = [zero] * len(DENOMINATIONS)
    per_class[6] = Scores(1.0, 1.0, 1.0)
    return Metrics(
        images=3,
        confusion_matrix=matrix,
        localization=Scores(0.75, 0.75, 0.75),
        micro=Scores(0.5, 0.5, 0.5),
        macro=Scores(0.125, 0.125, 0.125),
        per_class=per_class,
        fully_correct_images_ratio=1 / 3,
        total_amount_mae=12.5,
    )


def test_report_has_the_headline_numbers():
    report = to_markdown(metrics())

    assert "- Images: 3" in report
    assert "- Fully correct images: 33.3%" in report
    assert "- Total amount MAE: 12.5 cents" in report
    assert "| Micro | 0.500 | 0.500 | 0.500 |" in report


def test_table_rows_have_a_cell_per_column():
    """
    A row with a missing or extra cell would shift every value after it.
    """
    lines = to_markdown(metrics()).splitlines()

    assert "| 1euro | 1.000 | 1.000 | 1.000 | 2 |" in lines
    assert "| 2cent | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |" in lines
    assert "| 5cent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |" in lines
    assert "| extra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | |" in lines
