"""Analytics endpoints built from the persisted LearnerMemoryProfile."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException

from prism.api.schemas import AnalyticsSummary, ConceptStateOut
from prism.api.state import get_state


router = APIRouter(prefix="/analytics", tags=["analytics"])


def _label_for(state_obj, concept_id: int) -> Optional[str]:
    graph = state_obj.graph_data or {"nodes": []}
    for node in graph.get("nodes", []):
        if int(node["id"]) == int(concept_id):
            return str(node.get("label"))
    return None


@router.get("/{learner_id}", response_model=AnalyticsSummary)
def analytics_for(learner_id: str) -> AnalyticsSummary:
    state = get_state()
    with state.lock():
        profile = state.profiles.get(learner_id)
        if profile is None:
            if learner_id not in state.learners:
                raise HTTPException(status_code=404, detail="Unknown learner_id.")
            profile = state.build_profile(learner_id)

        by_concept = []
        recalls = []
        mastered = 0
        at_risk = 0
        for cid, s in sorted(profile.states.items()):
            p = s.recall_probability(0.0)
            recalls.append(p)
            if p >= 0.9 and s.n_reviews >= 2:
                mastered += 1
            if p < 0.5:
                at_risk += 1
            by_concept.append(
                ConceptStateOut(
                    concept_id=int(cid),
                    label=_label_for(state, int(cid)),
                    stability=float(s.stability),
                    p_recall=float(p),
                    n_reviews=int(s.n_reviews),
                    n_correct=int(s.n_correct),
                )
            )
        overall = float(sum(recalls) / len(recalls)) if recalls else 0.0
        return AnalyticsSummary(
            learner_id=learner_id,
            total_reviews=int(profile.total_reviews),
            mastered=mastered,
            at_risk=at_risk,
            overall_recall=overall,
            by_concept=by_concept,
        )
