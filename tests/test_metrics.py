import math

import pytest

from src.metrics import average_precision, precision_at_k, random_guessing


def test_precision_at_k():
    assert precision_at_k([True, False, True, False, False, True], k=5) == pytest.approx(0.4)


def test_average_precision_by_hand():
    # Matches at ranks 1 and 3: (1/1 + 2/3) / 2
    assert average_precision([True, False, True, False]) == pytest.approx(5 / 6)
    assert average_precision([True, True, False]) == 1.0
    assert average_precision([False, False, True]) == pytest.approx(1 / 3)


def test_no_match_has_no_average_precision():
    assert math.isnan(average_precision([False, False]))


def test_guessing_precision_is_the_share_of_matches():
    assert random_guessing([True] * 20 + [False] * 60)[0] == pytest.approx(0.25, abs=0.02)
