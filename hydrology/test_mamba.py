import unittest

import torch

from mamba_model import MambaForecaster, SelectiveSSMBlock


class MambaTests(unittest.TestCase):
    def test_selective_state_space_shape(self):
        block = SelectiveSSMBlock(4, inner_size=8, state_size=4)
        out = block(torch.randn(3, 30, 4))
        self.assertEqual(tuple(out.shape), (3, 30, 8))

    def test_forecaster_shape_and_series_identity(self):
        model = MambaForecaster(3, horizon=7, inner_size=8, state_size=4, embedding_size=3)
        x = torch.randn(5, 30, 2)
        sid = torch.tensor([0, 1, 2, 0, 1])
        out = model(x, sid)
        self.assertEqual(tuple(out.shape), (5, 7))
        self.assertFalse(torch.allclose(out[0], out[1]))

    def test_no_future_length_dependence_in_input_contract(self):
        model = MambaForecaster(1, horizon=7, inner_size=8, state_size=4, embedding_size=3)
        x = torch.randn(1, 30, 2)
        sid = torch.tensor([0])
        self.assertEqual(model(x, sid).shape[-1], 7)


if __name__ == "__main__":
    unittest.main()
