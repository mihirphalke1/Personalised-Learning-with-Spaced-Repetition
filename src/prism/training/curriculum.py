"""
2-stage curriculum manager for PRISM PPO training.

* Stage 1 (0 .. ``stage1_end``): cognitive penalty disabled so the agent
  focuses on scheduling fundamentals.
* Stage 2 (ramp): cognitive weight ramps linearly from 0 to ``target``.
* Stage 3 (remainder): cognitive weight held at ``target``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CurriculumManager:
    total_timesteps: int = 1_000_000
    stage1_fraction: float = 0.3
    ramp_fraction: float = 0.1
    target_cognitive_weight: float = 0.1

    def __post_init__(self) -> None:
        self.stage1_end = int(self.total_timesteps * float(self.stage1_fraction))
        self.ramp_end = self.stage1_end + int(self.total_timesteps * float(self.ramp_fraction))
        self.target = float(self.target_cognitive_weight)

    def get_cognitive_weight(self, current_step: int) -> float:
        step = int(current_step)
        if step < self.stage1_end:
            return 0.0
        if step < self.ramp_end:
            span = max(1, self.ramp_end - self.stage1_end)
            frac = (step - self.stage1_end) / span
            return float(self.target * frac)
        return float(self.target)
