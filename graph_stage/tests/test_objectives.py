import unittest

import torch

from rhbio.objectives import embedding_decorrelation_loss


class ObjectiveTests(unittest.TestCase):
    def test_decorrelation_penalizes_collapsed_embeddings(self):
        collapsed = torch.ones(64, 8)
        diverse = torch.randn(512, 8)
        collapsed_variance, collapsed_covariance = embedding_decorrelation_loss(
            collapsed
        )
        diverse_variance, diverse_covariance = embedding_decorrelation_loss(diverse)
        self.assertGreater(float(collapsed_variance), float(diverse_variance))
        self.assertTrue(torch.isfinite(collapsed_covariance))
        self.assertTrue(torch.isfinite(diverse_covariance))

    def test_decorrelation_loss_backpropagates(self):
        embeddings = torch.randn(64, 8, requires_grad=True)
        variance, covariance = embedding_decorrelation_loss(embeddings)
        (variance + covariance).backward()
        self.assertIsNotNone(embeddings.grad)
        self.assertTrue(torch.isfinite(embeddings.grad).all())


if __name__ == "__main__":
    unittest.main()
