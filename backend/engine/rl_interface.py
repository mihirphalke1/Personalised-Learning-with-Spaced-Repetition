"""
Placeholder RL agent interface for future ML-based scheduling.
Currently falls back to heuristic scheduler.
"""

from dataclasses import dataclass, field


@dataclass
class RLState:
    """State representation for the RL agent."""
    # Memory features
    stability: float = 0.0
    difficulty: float = 0.5
    interval: float = 0.0
    lapses: int = 0
    repetitions: int = 0
    forgetting_prob: float = 1.0

    # Behavioral features
    avg_response_time_ms: float = 0.0
    session_length: int = 0
    fatigue_proxy: float = 0.0  # Declining accuracy/speed indicator
    learning_pace: float = 0.0  # Words mastered per session

    # Graph features
    cluster_strength: float = 0.0  # Avg mastery of word's cluster
    neighbor_mastery: float = 0.0  # Avg mastery of synonym neighbors


ACTIONS = ["review", "introduce", "reinforce_prerequisite", "interleave", "defer"]


class RLAgent:
    """
    Placeholder RL agent. Designed to be replaced with a trained model.

    Future implementation:
    - State: memory + behavioral + graph features
    - Action: scheduling decision
    - Reward: long-term retention improvement
    - Algorithm: DQN / PPO
    """

    def __init__(self):
        self.enabled = False  # Set to True when a trained model is loaded

    def select_action(self, state: RLState) -> tuple[str, float]:
        """
        Select an action given the current state.
        Returns (action, confidence).
        Currently defers to heuristic scheduler.
        """
        if not self.enabled:
            return ("defer_to_heuristic", 0.0)

        # Placeholder logic — would be replaced by neural network inference
        if state.forgetting_prob > 0.7:
            return ("review", 0.8)
        elif state.repetitions == 0:
            return ("introduce", 0.6)
        elif state.cluster_strength < 0.4:
            return ("reinforce_prerequisite", 0.5)
        else:
            return ("defer", 0.3)

    def compute_state(
        self,
        word_state: dict,
        behavioral_signals: dict,
        graph_context: dict,
    ) -> RLState:
        """Extract features into an RLState for inference."""
        return RLState(
            stability=word_state.get("stability", 0),
            difficulty=word_state.get("difficulty", 0.5),
            interval=word_state.get("interval_days", 0),
            lapses=word_state.get("lapses", 0),
            repetitions=word_state.get("repetitions", 0),
            forgetting_prob=word_state.get("forgetting_prob", 1.0),
            avg_response_time_ms=behavioral_signals.get("avg_response_time_ms", 0),
            session_length=behavioral_signals.get("session_length", 0),
            fatigue_proxy=behavioral_signals.get("fatigue_proxy", 0),
            learning_pace=behavioral_signals.get("learning_pace", 0),
            cluster_strength=graph_context.get("cluster_strength", 0),
            neighbor_mastery=graph_context.get("neighbor_mastery", 0),
        )

    def compute_reward(self, previous_state: RLState, action: str, outcome: dict) -> float:
        """
        Compute reward signal for RL training.
        Placeholder — not used until training is enabled.
        """
        if outcome.get("response") == "know":
            return 1.0
        elif outcome.get("response") == "forgot":
            return -0.5
        return 0.0


# Global singleton
rl_agent = RLAgent()
