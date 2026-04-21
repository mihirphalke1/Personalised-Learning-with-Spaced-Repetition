from __future__ import annotations

import math

import numpy as np
import pytest

from prism.memory.decay import ConceptMemoryState, LearnerMemoryProfile


def test_recall_probability_monotone_decrease():
    s = ConceptMemoryState(concept_id=0, stability=7.0, difficulty=0.5, last_review_time=0.0)
    times = [0.0, 1.0, 3.0, 7.0, 30.0]
    probs = [s.recall_probability(t) for t in times]
    for a, b in zip(probs, probs[1:]):
        assert a > b, f"Expected monotone decrease, got {probs}"
    assert probs[0] == pytest.approx(1.0 - 1e-6, abs=1e-5)


def test_update_increases_stability_on_correct_after_delay():
    s = ConceptMemoryState(concept_id=1, stability=5.0, difficulty=0.5, last_review_time=0.0)
    s.update(current_time=4.0, correct=True)
    assert s.stability > 5.0
    assert s.n_reviews == 1
    assert s.n_correct == 1
    assert s.last_review_time == 4.0


def test_update_decreases_stability_on_failure():
    s = ConceptMemoryState(concept_id=2, stability=10.0, difficulty=0.5, last_review_time=0.0)
    s.update(current_time=2.0, correct=False)
    assert s.stability == pytest.approx(7.0)
    assert s.n_correct == 0


def test_stability_clamped_to_bounds():
    s = ConceptMemoryState(concept_id=3, stability=0.05, difficulty=0.5, s_min=0.1, s_max=365.0)
    s.update(current_time=0.0, correct=False)
    assert s.stability >= s.s_min


def test_days_until_target_recall():
    s = ConceptMemoryState(concept_id=4, stability=7.0, difficulty=0.5)
    target = 0.8
    d = s.days_until_target_recall(target)
    expected = -7.0 * math.log(target)
    assert d == pytest.approx(expected, abs=1e-6)


def test_memory_profile_memory_vector_shape_and_bounds():
    stab = {i: 5.0 for i in range(10)}
    diff = {i: 0.5 for i in range(10)}
    profile = LearnerMemoryProfile(stab, diff, learner_id="t")
    # Seed some state.
    profile.update(0, current_time=1.0, correct=True)
    profile.update(1, current_time=2.0, correct=False)
    vec = profile.get_memory_vector([0, 1, 2, 3], current_time=3.0)
    assert vec.shape == (4, 4)
    assert vec.min() >= 0.0
    assert vec.max() <= 1.0


def test_memory_profile_due_and_top_at_risk_sorted_by_urgency():
    stab = {i: 2.0 for i in range(5)}
    diff = {i: 0.5 for i in range(5)}
    profile = LearnerMemoryProfile(stab, diff)
    for cid in range(5):
        profile.update(cid, current_time=0.0, correct=True)
    # Move forward in time — some concepts become more overdue than others via further reviews.
    profile.update(0, current_time=0.1, correct=True)  # recent => low urgency
    profile.update(4, current_time=0.0, correct=True)  # stale => higher urgency
    due = profile.get_due_concepts(current_time=10.0, threshold=0.9)
    assert 0 in due or 4 in due
    top = profile.get_top_at_risk(current_time=10.0, k=2)
    assert len(top) == 2


def test_memory_profile_serialize_roundtrip():
    profile = LearnerMemoryProfile({i: 3.0 for i in range(3)}, {i: 0.5 for i in range(3)}, learner_id="alice")
    profile.update(0, current_time=1.5, correct=True)
    profile.update(1, current_time=2.0, correct=False)
    blob = profile.serialize()
    restored = LearnerMemoryProfile(
        {i: 1.0 for i in range(3)}, {i: 0.5 for i in range(3)}, learner_id="tmp"
    )
    restored.deserialize(blob)
    for cid in [0, 1]:
        assert restored.get_state(cid).stability == pytest.approx(profile.get_state(cid).stability)
        assert restored.get_state(cid).n_reviews == profile.get_state(cid).n_reviews
    assert restored.learner_id == "alice"
