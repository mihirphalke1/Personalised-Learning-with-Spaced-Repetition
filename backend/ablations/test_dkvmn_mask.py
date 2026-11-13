import unittest

import torch

from src.baselines.dkvmn import DKVMN, _valid_mask


class DKVMNMaskTests(unittest.TestCase):
    def test_concept_zero_is_valid_beyond_first_position(self):
        qs = [torch.tensor([3, 0, 2]), torch.tensor([0])]
        mask = _valid_mask(qs, 3, torch.device("cpu"))
        self.assertEqual(mask.tolist(), [[True, True, True], [True, False, False]])

    def test_current_response_cannot_change_current_prediction(self):
        torch.manual_seed(7)
        model = DKVMN(num_c=4, dim_s=6, size_m=3, dropout=0).eval()
        q = torch.tensor([[1, 0, 2]])
        a = model(q, torch.tensor([[1, 0, 0]]))
        b = model(q, torch.tensor([[1, 1, 0]]))
        self.assertTrue(torch.allclose(a[:, 1], b[:, 1]))
        self.assertFalse(torch.allclose(a[:, 2], b[:, 2]))


if __name__ == "__main__":
    unittest.main()
