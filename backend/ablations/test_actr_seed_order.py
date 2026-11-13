import unittest

import numpy as np

from scripts import _sim_common as sim
from src.reinforcement_learning.actr_learner import ACTRLearner, ACTRParams


class _FirstItem:
    def select(self, student_id, seen, at_time):
        return seen[0], {}

    def update(self, *args):
        pass


class _ZeroLoad:
    def reset(self):
        pass

    def observe(self, *args):
        return 0.0


class ACTRSeedOrderTests(unittest.TestCase):
    def test_episode_seed_precedes_ability_draw(self):
        labels = [f'c{i}' for i in range(8)]
        prior_steps = sim.MAX_STEPS
        try:
            sim.MAX_STEPS = 2
            results = []
            for _ in range(2):
                learner = ACTRLearner(labels, ACTRParams())
                _, episodes = sim.run_sim(_FirstItem(), learner, _ZeroLoad(), labels,
                                          sched_seed=1, n_episodes=3, seed_base=300)
                results.append(np.asarray(episodes))
            np.testing.assert_array_equal(*results)
        finally:
            sim.MAX_STEPS = prior_steps


if __name__ == '__main__':
    unittest.main()
