from __future__ import annotations

import pytest

from prism.training.curriculum import CurriculumManager


def test_stage1_zero_weight():
    c = CurriculumManager(total_timesteps=1000, stage1_fraction=0.3, ramp_fraction=0.1, target_cognitive_weight=0.1)
    assert c.get_cognitive_weight(0) == 0.0
    assert c.get_cognitive_weight(299) == 0.0


def test_ramp_monotonic_and_reaches_target():
    c = CurriculumManager(total_timesteps=1000, stage1_fraction=0.3, ramp_fraction=0.1, target_cognitive_weight=0.1)
    assert c.get_cognitive_weight(300) == pytest.approx(0.0, abs=1e-6)
    w_mid = c.get_cognitive_weight(350)
    w_near_end = c.get_cognitive_weight(399)
    assert 0.0 < w_mid < w_near_end <= 0.1 + 1e-9


def test_stage3_holds_target():
    c = CurriculumManager(total_timesteps=1000, stage1_fraction=0.3, ramp_fraction=0.1, target_cognitive_weight=0.2)
    assert c.get_cognitive_weight(500) == pytest.approx(0.2)
    assert c.get_cognitive_weight(999) == pytest.approx(0.2)
