# Hybrid two-GPU TSQR-SVD (isolated prototype)

This directory contains the first isolated implementation of the approved
hybrid execution route. The original `SVDLLM.py` and its CLI are unchanged.

## Scope

- Two distinct CUDA devices perform local QR on two row blocks.
- Local Q/R factors are staged back to CPU memory.
- The stacked small R factor is QR/SVD-factorized on one reducer GPU.
- Retained left singular vectors are recovered blockwise.
- FP64 Cholesky inversion is performed before the FP32 cast, matching the
  current SVD-LLM code path.
- Tall matrices (e.g. LLaMA up_proj) use direct row TSQR.
- Wide matrices (e.g. LLaMA down_proj) factor `(W @ L).T`, then swap
  left/right singular-vector roles before inverse whitening.
- Square matrices (e.g. q_proj) are deliberately rejected by this TSQR path.

## CPU algebra tests

From this directory:

```bash
python -m unittest -v test_hybrid_tsqr.py
```

These are small CPU algebra tests only. They do not validate CUDA streams,
RTX 5090 execution, peak GPU memory, or real LLaMA matrices.

## Prototype API

```python
from hybrid_tsqr import svdllm_whitened_tsqr_svd

result = svdllm_whitened_tsqr_svd(
    weight=weight_cpu,
    scaling_cholesky=layer_profile_cpu,  # FP64
    rank=rank,
    devices=(torch.device("cuda:0"), torch.device("cuda:1")),
    reducer_device=torch.device("cuda:0"),
)

# Reconstruct the same low-rank factor convention used by SVD-LLM:
sqrt_s = result.s.sqrt()
factor_u = result.u * sqrt_s.unsqueeze(0)
factor_v = sqrt_s.unsqueeze(1) * result.vh_unwhitened
```

The returned tensors are CPU-resident. The caller is responsible for moving
the factors to the model's target device and replacing the appropriate module
weights. No model mutation or checkpoint write is performed by this module.

## Before any real-matrix run

1. Confirm the selected two GPUs are available and have sufficient free memory.
2. Run the CPU algebra tests.
3. Run one real layer-0 up_proj test against a single-GPU reference SVD.
4. Check singular values, whitened rank-k reconstruction, inverse-whitened
   weight reconstruction, finite values, and peak memory on both GPUs.
5. Only after up_proj passes, test transposed down_proj.
6. Do not pass q_proj to this implementation; design a separate square-matrix
   distributed QR path.
7. Do not run all 32 layers or integrate LoRA until the per-matrix tests pass.

The module has not yet been run on CUDA in this development environment.
