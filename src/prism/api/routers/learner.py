"""Learner CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from prism.api.schemas import LearnerProfile, LearnerProfileIn
from prism.api.state import get_state


router = APIRouter(prefix="/learner", tags=["learner"])


@router.post("", response_model=LearnerProfile, status_code=201)
def create_learner(payload: LearnerProfileIn) -> LearnerProfile:
    state = get_state()
    with state.lock():
        if payload.learner_id in state.learners:
            raise HTTPException(status_code=409, detail="Learner already exists.")
        record = payload.model_dump()
        record.update({"session_count": 0, "total_reviews": 0})
        state.learners[payload.learner_id] = record
        state.build_profile(payload.learner_id)
        return LearnerProfile(**record)


@router.get("/{learner_id}", response_model=LearnerProfile)
def get_learner(learner_id: str) -> LearnerProfile:
    state = get_state()
    with state.lock():
        if learner_id not in state.learners:
            raise HTTPException(status_code=404, detail="Learner not found.")
        profile = state.profiles.get(learner_id)
        record = dict(state.learners[learner_id])
        if profile is not None:
            record["session_count"] = profile.session_count
            record["total_reviews"] = profile.total_reviews
        return LearnerProfile(**record)


@router.get("", response_model=list[LearnerProfile])
def list_learners() -> list[LearnerProfile]:
    state = get_state()
    with state.lock():
        return [LearnerProfile(**record) for record in state.learners.values()]
