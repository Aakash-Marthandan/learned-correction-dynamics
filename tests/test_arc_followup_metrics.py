import numpy as np
from recursive_reasoning.arc_decode import crop_tokens
from arc_followups import paired, temporal


def test_crop_uses_origin_rectangle_and_first_height_tie():
    tokens = np.zeros((30, 30), dtype=np.uint8)
    tokens[0, :4] = [2, 3, 4, 5]
    tokens[1, :2] = [6, 7]
    # Both 1x4 and 2x2 have area four; native convention returns 1x4.
    assert crop_tokens(tokens).tolist() == [[0, 1, 2, 3]]
    tokens[2, :2] = [8, 9]
    assert crop_tokens(tokens).tolist() == [[0, 1], [4, 5], [6, 7]]
    assert crop_tokens(np.zeros(900, dtype=np.uint8)).shape == (0, 0)


def test_loss_and_terminal_loss_are_distinct_events():
    recovered = temporal([False, True, False, True])
    assert recovered["first"] == 2 and recovered["any_loss"]
    assert recovered["final"] and not recovered["terminal_loss"]
    assert temporal([True, False])["terminal_loss"]
    assert temporal([False, False])["first"] is None


def test_equal_accuracy_does_not_hide_paired_changes():
    assert paired([True, False, True], [False, True, True]) == dict(
        n=3, before=2, after=2, gains=1, losses=1)
