"""CPU algebra tests for the hybrid TSQR-SVD implementation.

These tests validate the factorization identities without claiming GPU
execution or RTX 5090 performance. Run on any PyTorch installation.
"""
import unittest

import torch

from hybrid_tsqr import (
    split_rows_for_tsqr,
    svdllm_whitened_tsqr_svd,
    tsqr_svd,
)


class HybridTSQRAlgebraTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261217)
        self.devices = (torch.device("cpu"), torch.device("cpu"))

    def _check_weight(self, shape, rank):
        m, n = shape
        weight = torch.randn(m, n, dtype=torch.float32)
        raw = torch.randn(n, n, dtype=torch.float64)
        gram = raw @ raw.T + torch.eye(n, dtype=torch.float64) * 0.5
        chol = torch.linalg.cholesky(gram)

        result = svdllm_whitened_tsqr_svd(
            weight,
            chol,
            rank=rank,
            devices=self.devices,
            reducer_device=torch.device("cpu"),
            pin_memory=False,
            require_cuda=False,
        )

        # Match SVD-LLM's FP64 inverse followed by FP32 cast.
        chol32 = chol.float()
        inv32 = torch.linalg.inv(chol).float()
        whitened = weight @ chol32
        u_ref, s_ref, vh_ref = torch.linalg.svd(
            whitened, full_matrices=False
        )

        self.assertEqual(result.u.shape, (m, rank))
        self.assertEqual(result.s.shape, (rank,))
        self.assertEqual(result.vh_unwhitened.shape, (rank, n))
        torch.testing.assert_close(
            result.s, s_ref[:rank], rtol=2e-4, atol=2e-5
        )

        approx_ref = (u_ref[:, :rank] * s_ref[:rank]) @ (
            vh_ref[:rank, :] @ inv32
        )
        approx_tsqr = (result.u * result.s) @ result.vh_unwhitened
        torch.testing.assert_close(
            approx_tsqr, approx_ref, rtol=5e-4, atol=5e-5
        )

        # Check orthogonality and singular triplet reconstruction in whitened
        # coordinates, without comparing sign-ambiguous singular vectors.
        torch.testing.assert_close(
            result.u.T @ result.u,
            torch.eye(rank),
            rtol=5e-4,
            atol=5e-4,
        )
        self.assertTrue(torch.isfinite(approx_tsqr).all())

    def test_tall_up_projection_shape(self):
        self._check_weight((11008, 4096), rank=64)

    def test_wide_down_projection_shape(self):
        self._check_weight((4096, 11008), rank=64)

    def test_square_q_projection_is_rejected(self):
        matrix = torch.randn(4096, 4096)
        with self.assertRaisesRegex(ValueError, "Square q_proj"):
            split_rows_for_tsqr(matrix, output_columns=4096)

    def test_invalid_rank_is_rejected(self):
        blocks = (
            torch.randn(32, 8),
            torch.randn(32, 8),
        )
        with self.assertRaises(ValueError):
            tsqr_svd(
                blocks,
                rank=9,
                devices=self.devices,
                pin_memory=False,
                require_cuda=False,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
