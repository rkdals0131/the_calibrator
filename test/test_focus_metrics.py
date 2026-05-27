"""Tests for focus metric normalization and score fusion."""

import numpy as np

from the_calibrator.focus.normalizer import RollingPercentileNormalizer
from the_calibrator.focus.scorer import FocusScorer


def test_rolling_percentile_normalizer_clips_to_unit_interval():
    """Rolling percentile normalization returns values in [0, 1]."""
    normalizer = RollingPercentileNormalizer(window=5)
    values = [normalizer.update({'metric': float(i)})['metric'] for i in range(10)]
    assert all(0.0 <= value <= 1.0 for value in values)
    assert values[-1] == 1.0


def test_focus_scorer_scores_sharper_image_higher_after_history():
    """A high-frequency image should score above a flat image."""
    scorer = FocusScorer(window=10)
    flat = np.full((80, 80, 3), 127, dtype=np.uint8)
    sharp = flat.copy()
    sharp[:, ::2] = 0
    sharp[:, 1::2] = 255
    for _ in range(4):
        scorer.score(flat)
    sharp_score = scorer.score(sharp).score
    flat_score = scorer.score(flat).score
    assert sharp_score > flat_score


def test_focus_scorer_smooths_first_sharp_jump():
    """Gamma and EMA keep a sudden sharp frame from immediately saturating."""
    scorer = FocusScorer(window=10, gamma=1.6, ema_alpha=0.2)
    flat = np.full((80, 80, 3), 127, dtype=np.uint8)
    sharp = flat.copy()
    sharp[:, ::2] = 0
    sharp[:, 1::2] = 255
    for _ in range(4):
        scorer.score(flat)
    score = scorer.score(sharp)
    assert score.fused_score > 0.5
    assert 0.0 < score.score < 0.5
