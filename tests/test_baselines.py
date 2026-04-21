from __future__ import annotations

import pytest

from prism.baselines import FSRSScheduler, HLRScheduler, RandomScheduler, SM2Scheduler


def _ids(n: int) -> list[int]:
    return list(range(n))


# --- SM-2 -----------------------------------------------------------------


def test_sm2_select_action_in_concept_range():
    s = SM2Scheduler(_ids(5))
    a = s.select_action(current_time=0.0)
    assert 0 <= a < 5


def test_sm2_interval_grows_on_repeated_success():
    s = SM2Scheduler([0])
    for t in (0.0, 1.0, 7.0, 20.0, 50.0):
        s.update(0, current_time=t, correct=1.0)
    state = s._states[0]
    assert state.interval_days > 6.0
    assert state.ef >= 2.5  # EF grows on perfect recall


def test_sm2_failure_resets_interval():
    s = SM2Scheduler([0])
    for t in (0.0, 1.0, 7.0):
        s.update(0, current_time=t, correct=1.0)
    s.update(0, current_time=10.0, correct=0.0)
    assert s._states[0].interval_days == pytest.approx(1.0)
    assert s._states[0].n_reviews == 0


# --- FSRS -----------------------------------------------------------------


def test_fsrs_predict_recall_monotone_in_time():
    s = FSRSScheduler([0])
    s.update(0, current_time=0.0, correct=True)
    p0 = s.predict_recall(0, current_time=0.0)
    p1 = s.predict_recall(0, current_time=5.0)
    p2 = s.predict_recall(0, current_time=30.0)
    assert p0 >= p1 >= p2


def test_fsrs_stability_grows_on_success():
    s = FSRSScheduler([0])
    for t in (0.0, 2.0, 5.0, 10.0):
        s.update(0, current_time=t, correct=True)
    assert s._states[0].stability > 1.0


def test_fsrs_selects_concept_with_lowest_recall():
    s = FSRSScheduler([0, 1])
    s.update(0, current_time=0.0, correct=True)  # fresh
    s.update(1, current_time=0.0, correct=True)
    s.update(0, current_time=10.0, correct=True)  # review concept 0 more recently
    # at t=20, concept 1 should have lower recall
    chosen = s.select_action(current_time=20.0)
    assert chosen == 1


# --- HLR ------------------------------------------------------------------


def test_hlr_predict_recall_halves_at_half_life():
    s = HLRScheduler([0])
    s.update(0, current_time=0.0, correct=True)
    import math

    h = math.exp(s._states[0].log_half_life)
    p_at_h = s.predict_recall(0, current_time=h)
    assert p_at_h == pytest.approx(0.5, abs=1e-3)


def test_hlr_update_increases_half_life_on_correct():
    s = HLRScheduler([0])
    h0 = s._states[0].log_half_life
    s.update(0, current_time=0.0, correct=True)
    s.update(0, current_time=1.0, correct=True)
    s.update(0, current_time=3.0, correct=True)
    assert s._states[0].log_half_life >= h0


# --- Random ---------------------------------------------------------------


def test_random_deterministic_with_seed():
    s1 = RandomScheduler(_ids(5), seed=7)
    s2 = RandomScheduler(_ids(5), seed=7)
    picks1 = [s1.select_action(0) for _ in range(10)]
    picks2 = [s2.select_action(0) for _ in range(10)]
    assert picks1 == picks2


# --- API uniformity -------------------------------------------------------


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SM2Scheduler(_ids(5)),
        lambda: FSRSScheduler(_ids(5)),
        lambda: HLRScheduler(_ids(5)),
        lambda: RandomScheduler(_ids(5), seed=0),
    ],
)
def test_all_schedulers_implement_same_api(factory):
    s = factory()
    a = s.select_action(current_time=0.0)
    assert isinstance(a, int)
    assert 0 <= a < 5
    s.update(a, current_time=0.0, correct=True)
    p = s.predict_recall(a, current_time=1.0)
    assert 0.0 <= p <= 1.0
    assert isinstance(s.state_snapshot(), dict)
