import os
import torch

from utils.model_utils import get_model_from_huggingface


MODEL_PATH = "/home/xys/models/SVD-LLM/llama-7b-hf"
WHITENING_PATH = "./tsqr_whitening_experiment/llama7b_layer0_whitening.pt"

GPU0 = 3
GPU1 = 4

TARGETS = {
    "self_attn.q_proj": 1638,
    "mlp.up_proj": 2388,
    "mlp.down_proj": 2388,
}


def main():
    print("=" * 70)
    print("LLaMA-7B real-matrix TSQR-SVD experiment: preflight")
    print("=" * 70)

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() > max(GPU0, GPU1)

    for idx in [GPU0, GPU1]:
        print(
            f"GPU {idx}: {torch.cuda.get_device_name(idx)}, "
            f"free memory: "
            f"{torch.cuda.mem_get_info(idx)[0] / 1024**3:.2f} GiB"
        )

    assert os.path.exists(MODEL_PATH)
    assert os.path.exists(WHITENING_PATH)

    print("\n[1] Loading Whitening matrices")
    data = torch.load(
        WHITENING_PATH,
        map_location="cpu",
        weights_only=False,
    )

    profiling = data["profiling_mat"]

    print("Model:", data["model"])
    print("Layer:", data["layer"])
    print("Dataset:", data["dataset"])
    print("Samples:", data["nsamples"])
    print("Sequence length:", data["seqlen"])

    print("\n[2] Loading model on CPU")
    model, tokenizer = get_model_from_huggingface(MODEL_PATH)
    model.eval()

    layer0 = model.model.layers[0]

    print("\n[3] Checking target weights and Whitening matrices")

    for name, rank in TARGETS.items():
        module = dict(layer0.named_modules())[name]

        W = module.weight.detach()

        L = profiling[name]

        m, n = W.shape
        expected_rank = int(m * n * 0.8 / (m + n))

        print(f"\n{name}")
        print("  Weight shape:", tuple(W.shape))
        print("  Weight dtype:", W.dtype)
        print("  Whitening shape:", tuple(L.shape))
        print("  Whitening dtype:", L.dtype)
        print("  Expected Rank:", expected_rank)
        print("  Configured Rank:", rank)

        assert W.dtype == torch.float16
        assert L.dtype == torch.float64
        assert tuple(L.shape) == (n, n)
        assert expected_rank == rank

        del W, L, module

    print("\n[4] Preflight passed")
    print("No SVD has been executed.")
    print("No model checkpoint or Whitening file has been modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
