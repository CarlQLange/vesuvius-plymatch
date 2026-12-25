import numpy as np
import pytest
import torch

from plymatch import probabilities
from plymatch.join import agreed
from plymatch.network import CONTEXT, trained
from plymatch.strips import BANDS, DEPTHS, Strip, along_fibres, cut, moved, smoothest, window

RNG = np.random.default_rng(0)
PIXEL = 0.009362


def fibres(width, lean=0.0):
    """A strip of random parallel fibres that drift sideways by `lean` pixels a band."""
    pattern = np.repeat(RNG.random(width // 4 + 40), 4)
    at = np.arange(width) + 60
    rows = np.stack([np.interp(at - lean * band, np.arange(len(pattern)), pattern) for band in range(BANDS)])
    return Strip(np.repeat(100 + 50 * rows[None], DEPTHS, 0).astype(np.float32), np.ones((BANDS, width), np.float16), 0)


@pytest.mark.parametrize("lean", [-3, 0, 2])
def test_follows_leaning_fibres(lean):
    _, found = along_fibres(fibres(1500, lean), PIXEL)
    assert np.median(found) == pytest.approx(lean, abs=0.3)


def test_the_same_fibres_agree_better_than_others():
    one, other = (along_fibres(fibres(1024 + 2 * CONTEXT + 64), PIXEL)[0].astype(np.float32) for _ in range(2))
    near = torch.from_numpy(one[None, :, :, 32:-32].copy())
    with torch.inference_mode():
        for net in trained():
            for upright in (True, False):
                pattern = net.pattern(near, upright)[0, :, 96:-96]
                same, different = (net.pattern(torch.from_numpy(s[None].copy()), upright)[0, :, 80:-80] for s in (one, other))
                assert net.agreement(pattern, same) > net.agreement(pattern, different) + 0.1


def test_path_follows_the_likeliest_row():
    truth = np.clip(np.arange(40) // 5, 0, 6)
    likeness = np.zeros((9, 40))
    likeness[truth, np.arange(40)] = 1
    assert (smoothest(likeness) == truth).all()


def test_moving_by_whole_pixels_changes_nothing_else():
    row = np.arange(10, dtype=np.float32)
    assert moved(row, np.array([2, 5, 8])).tolist() == [2, 5, 8]


def test_outside_the_canvas_is_empty():
    class Canvas:
        length, width = 6, 6

        class seg:
            shape, _chunks = (2, 6, 6), {}

        def window(self, u, v, h, w):
            return np.ones((2, h, w), np.uint8)

    assert window(Canvas(), -2, 4, 4, 4).sum() == 2 * 2 * 2


def test_cut_finds_a_sheet_off_the_middle():
    layers = np.full((28, 64, 64), 20, np.uint8)
    layers[17] = 200
    strip = cut(layers, 0, 9.362)
    assert strip.fibres.mean((1, 2)).argmax() == DEPTHS // 2


def test_a_near_match_beats_a_far_one_and_nothing_beats_noise():
    likely = probabilities([6.0, 0.2, 0.1], [20.0, 100.0, 300.0])
    assert likely.sum() == pytest.approx(1) and likely.argmax() == 0
    assert probabilities([0.1, 0.0], [900.0, 900.0]).argmax() == 2


def test_joins_only_when_each_side_leads_to_the_other():
    sure, unsure = [("a", 0.95, 8.0), ("b", 0.02, 0.1)], [("a", 0.1, 1.0), ("b", 0.6, 3.0)]
    assert agreed(sure, {"a"}, sure, {"a"})["join"]
    assert not agreed(sure, {"a"}, unsure, {"a"})["join"]
    assert not agreed(sure, {"b"}, sure, {"a"})["join"]


def test_traces_of_the_same_piece_share_their_chance():
    split = [("a", 0.48, 8.0), ("a again", 0.48, 8.0), ("b", 0.02, 0.1)]
    assert agreed(split, {"a", "a again"}, split, {"a", "a again"})["join"]
    assert not agreed(split, {"a"}, split, {"a"})["join"]
