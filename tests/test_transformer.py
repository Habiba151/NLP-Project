import unittest
import torch
from models.transformer.model import MedicalTransformer


class EncoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MedicalTransformer(10, heads=4)

    def test_position_zero(self):
        pe = self.model.position
        torch.testing.assert_close(pe[0, 0::2], torch.zeros(16))
        torch.testing.assert_close(pe[0, 1::2], torch.ones(16))
        self.assertFalse(torch.equal(pe[0], pe[1]))

    def test_padding_does_not_change_logits(self):
        self.model.eval()
        short = self.model(torch.tensor([[2, 3]]))
        padded = self.model(torch.tensor([[2, 3, 0, 0]]))
        torch.testing.assert_close(short, padded)

    def test_loss_reaches_attention(self):
        logits = self.model(torch.tensor([[1, 2, 0], [3, 4, 5]]))
        self.assertEqual(logits.shape, (2, 7))
        torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])).backward()
        grad = self.model.attention.in_proj_weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum(), 0)
