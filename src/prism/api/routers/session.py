"""Session lifecycle endpoints: start a session, step through it, check status."""

from __future__ import annotations

import uuid
from typing import Dict

import numpy as np
from fastapi import APIRouter, HTTPException

from prism.api.schemas import (
    SessionAction,
    SessionResult,
    SessionStartIn,
    SessionStatus,
    SessionStepIn,
)
from prism.api.state import ActiveSession, get_state
from prism.envs.prism_env import ACTION_NAMES, END_SESSION, encode_action, decode_action
from prism.envs.simulated_learner import SimulatedLearner


router = APIRouter(prefix="/session", tags=["session"])


def _concept_label(state_obj, concept_id: int) -> str | None:
    if concept_id < 0:
        return None
    graph = state_obj.graph_data or {"nodes": []}
    for node in graph.get("nodes", []):
        if int(node["id"]) == int(concept_id):
            return node.get("label")
    return None


def _pending_action(state_obj, session: ActiveSession) -> SessionAction | None:
    if session.done:
        return None
    rng = np.random.RandomState(session.step + 1)
    action_idx = state_obj.select_action(session, rng=rng)
    action_type, concept_id = decode_action(action_idx, session.env.n_concepts)
    session.last_action = {"action_idx": int(action_idx)}
    return SessionAction(
        action_type=ACTION_NAMES.get(action_type, "unknown"),
        concept_id=int(concept_id),
        concept_label=_concept_label(state_obj, int(concept_id)),
    )


@router.post("/start", response_model=SessionResult, status_code=201)
def start_session(payload: SessionStartIn) -> SessionResult:
    state = get_state()
    with state.lock():
        if payload.learner_id not in state.learners:
            # Auto-register an anonymous learner so the dev experience is smooth.
            state.learners[payload.learner_id] = {
                "learner_id": payload.learner_id,
                "base_ability": 0.7,
                "learning_rate": 1.0,
                "fatigue_rate": 1.0,
                "goal_concepts": payload.goal_concepts or [],
                "session_count": 0,
                "total_reviews": 0,
            }

        record = state.learners[payload.learner_id]
        env = state.build_env(max_steps=payload.max_steps)
        learner_obj = SimulatedLearner(
            base_ability=float(record["base_ability"]),
            learning_rate=float(record["learning_rate"]),
            fatigue_rate=float(record["fatigue_rate"]),
            seed=abs(hash(payload.learner_id)) % (2**31),
        )
        obs, info = env.reset(
            seed=abs(hash(payload.learner_id)) % (2**31),
            options={"learner_profile": learner_obj},
        )

        goals = payload.goal_concepts or record.get("goal_concepts") or info.get("goal_concepts", [])
        session_id = str(uuid.uuid4())
        session = ActiveSession(
            session_id=session_id,
            learner_id=payload.learner_id,
            env=env,
            max_steps=payload.max_steps,
            goal_concepts=[int(x) for x in goals],
        )
        state.sessions[session_id] = session

        record["session_count"] = int(record.get("session_count", 0)) + 1
        next_action = _pending_action(state, session)

        return SessionResult(
            session_id=session_id,
            learner_id=payload.learner_id,
            step=0,
            max_steps=payload.max_steps,
            done=False,
            last_action=None,
            next_action=next_action,
            reward=0.0,
            info={},
        )


@router.post("/step", response_model=SessionResult)
def step_session(payload: SessionStepIn) -> SessionResult:
    state = get_state()
    with state.lock():
        session = state.sessions.get(payload.session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown session_id.")
        if session.done:
            raise HTTPException(status_code=409, detail="Session already finished.")
        if not session.last_action or "action_idx" not in session.last_action:
            raise HTTPException(
                status_code=409,
                detail="No pending action. Call /session/start first.",
            )

        action_idx = int(session.last_action["action_idx"])

        obs, reward, terminated, truncated, info = session.env.step(action_idx)
        # Override the simulator's correctness with the user-supplied outcome
        # so the memory update reflects reality. We replay the memory update
        # by inspecting the action type and concept.
        at_str = info.get("action_type")
        if at_str not in (None, "defer", "end_session"):
            cid = int(info["concept_id"])
            mem = session.env._memory
            if mem is not None:
                # Rewind: the env already applied a Bernoulli correct outcome;
                # apply a correction so the final state matches `payload.correct`.
                st = mem.get_state(cid)
                # Flip n_correct if simulator and human disagree.
                sim_correct = bool(info.get("correct", False))
                if sim_correct != payload.correct:
                    if sim_correct and not payload.correct:
                        st.n_correct = max(0, st.n_correct - 1)
                        st.stability = max(st.s_min, st.stability * 0.7 / 1.05)
                    elif (not sim_correct) and payload.correct:
                        st.n_correct += 1
                        st.stability = min(st.s_max, st.stability * 1.05 / 0.7)

        session.step += 1
        session.total_reward += float(reward)
        done = bool(terminated or truncated) or session.step >= session.max_steps
        session.done = done
        last_cid = int(info.get("concept_id", -1))
        if last_cid >= 0:
            session.recent_concepts = ([last_cid] + session.recent_concepts)[:10]
        session.last_action = None

        state.profiles.setdefault(session.learner_id, session.env._memory)
        record = state.learners.get(session.learner_id)
        if record is not None:
            record["total_reviews"] = int(record.get("total_reviews", 0)) + 1

        last_action_out = SessionAction(
            action_type=str(at_str) if at_str else "unknown",
            concept_id=last_cid,
            concept_label=_concept_label(state, last_cid),
        )
        next_action = None if done else _pending_action(state, session)

        clean_info = {
            k: float(v)
            for k, v in info.items()
            if isinstance(v, (int, float, bool)) and k not in ("action_type", "concept_id")
        }
        return SessionResult(
            session_id=session.session_id,
            learner_id=session.learner_id,
            step=session.step,
            max_steps=session.max_steps,
            done=done,
            last_action=last_action_out,
            next_action=next_action,
            reward=float(reward),
            info=clean_info,
        )


@router.get("/{session_id}/status", response_model=SessionStatus)
def session_status(session_id: str) -> SessionStatus:
    state = get_state()
    with state.lock():
        session = state.sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown session_id.")
        return SessionStatus(
            session_id=session.session_id,
            learner_id=session.learner_id,
            step=session.step,
            max_steps=session.max_steps,
            done=session.done,
            total_reward=float(session.total_reward),
            recent_concepts=list(session.recent_concepts),
        )
