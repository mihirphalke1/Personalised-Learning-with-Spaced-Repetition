"""Regression checks for DKT target leakage and valid concept-zero targets."""
import unittest
import pandas as pd
import torch
from src.baselines.dkt import DKTModel, DKTScheduler, _next_response_batch, train_dkt


class DKTAlignmentTests(unittest.TestCase):
    def test_next_targets_and_padding(self):
        batch = [(torch.tensor([1, 0, 2]), torch.tensor([0, 1, 0])),
                 (torch.tensor([0, 0]), torch.tensor([1, 0]))]
        q, r, nq, nr, mask = _next_response_batch(batch, torch.device('cpu'))
        self.assertEqual(q.tolist(), [[1, 0], [0, 0]])
        self.assertEqual(r.tolist(), [[0, 1], [1, 0]])
        self.assertEqual(nq[mask].tolist(), [0, 2, 0])
        self.assertEqual(nr[mask].tolist(), [1, 0, 0])
        self.assertEqual(mask.tolist(), [[True, True], [True, False]])

    def test_future_response_cannot_change_earlier_prediction(self):
        torch.manual_seed(1)
        model = DKTModel(3, 8, 0).eval()
        q = torch.tensor([[0, 1, 2]])
        with torch.no_grad():
            a = model(q, torch.tensor([[1, 0, 0]]))
            b = model(q, torch.tensor([[1, 0, 1]]))
        torch.testing.assert_close(a[:, :2], b[:, :2], rtol=0, atol=0)
        sched = DKTScheduler(model, {'a': 0, 'b': 1, 'c': 2})
        sched.update(7, 'a', 1, 0, None)
        self.assertAlmostEqual(sched.retrievability(7, 'b', None), a[0, 0, 1].item())

    def test_single_response_has_no_training_target(self):
        df = pd.DataFrame({'student_id': [1], 'timestamp': [pd.Timestamp('2024-01-01')],
                           'concept_label': ['a'], 'correct': [1]})
        with self.assertRaisesRegex(ValueError, 'at least two'):
            train_dkt(df, {'a': 0}, n_concepts=1, hidden_dim=8, n_epochs=1,
                      device=torch.device('cpu'))


if __name__ == '__main__':
    unittest.main()
