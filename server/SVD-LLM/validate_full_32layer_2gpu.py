import os
import gc
import time
import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/home/xys/models/SVD-LLM/llama-7b-hf"

DEVICE0 = torch.device("cuda:0")
DEVICE1 = torch.device("cuda:1")

SEQ_LENGTHS = [128, 512]
DTYPE = torch.float16
SEED = 42

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

print("=" * 80)
print("FULL LLAMA-7B: SINGLE GPU vs TWO GPU LOGITS VALIDATION")
print("=" * 80)
print("GPU 0:", torch.cuda.get_device_name(0))
print("GPU 1:", torch.cuda.get_device_name(1))
print("Precision:", DTYPE)
print("Sequence lengths:", SEQ_LENGTHS)

# ---------------------------------------------------------
# 1. Load tokenizer and model
# ---------------------------------------------------------
print("\n[1/5] Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    use_fast=False,
)

print("Tokenizer loaded.")
print("\n[2/5] Loading complete LLaMA-7B model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=DTYPE,
    low_cpu_mem_usage=True,
)

model.eval()

config = model.config
num_layers = config.num_hidden_layers

assert num_layers == 32, f"Expected 32 layers, got {num_layers}"

print("Number of layers:", num_layers)
print("Hidden size:", config.hidden_size)
print("Vocabulary size:", config.vocab_size)

# ---------------------------------------------------------
# 2. Prepare input sequences
# ---------------------------------------------------------
print("\n[3/5] Preparing input sequences...")

text = (
    "Large language models use transformer networks to process "
    "sequences of tokens. We are validating numerical consistency "
    "between single GPU inference and two GPU model parallel inference. "
) * 100

encoded = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=True,
)

all_results = []

# ---------------------------------------------------------
# 3. Single GPU reference
# ---------------------------------------------------------
print("\n[4/5] Running single GPU reference...")

model = model.to(DEVICE0)
model.eval()

single_results = {}

for seq_len in SEQ_LENGTHS:
    print(f"\nSingle GPU: sequence length = {seq_len}")

    input_ids = encoded["input_ids"][:, :seq_len].contiguous()

    if input_ids.shape[1] != seq_len:
        raise RuntimeError(
            f"Tokenizer produced only {input_ids.shape[1]} tokens; "
            f"cannot test requested length {seq_len}."
        )

    input_ids = input_ids.to(DEVICE0)

    with torch.inference_mode():
        torch.cuda.synchronize(0)
        start = time.perf_counter()

        output = model(
            input_ids=input_ids,
            use_cache=False,
            return_dict=True,
        )

        torch.cuda.synchronize(0)
        elapsed = time.perf_counter() - start

        logits = output.logits.detach().cpu()

    single_results[seq_len] = logits

    print("Logits shape:", tuple(logits.shape))
    print(f"Single GPU time: {elapsed * 1000:.3f} ms")

    del input_ids, output, logits
    gc.collect()
    torch.cuda.empty_cache()

# ---------------------------------------------------------
# 4. Move model layers to two GPUs
# ---------------------------------------------------------
print("\nMoving model layers to two GPUs...")

model = model.cpu()
torch.cuda.empty_cache()
gc.collect()

base = model.model

assert len(base.layers) == 32

# GPU 0: embedding + layers 0~15
base.embed_tokens = base.embed_tokens.to(DEVICE0)

for i in range(16):
    base.layers[i] = base.layers[i].to(DEVICE0)

# GPU 1: layers 16~31 + final norm + lm_head
for i in range(16, 32):
    base.layers[i] = base.layers[i].to(DEVICE1)

base.norm = base.norm.to(DEVICE1)
model.lm_head = model.lm_head.to(DEVICE1)

torch.cuda.synchronize(0)
torch.cuda.synchronize(1)

print("GPU 0: Embedding + Layers 0~15")
print("GPU 1: Layers 16~31 + Final Norm + LM Head")

# ---------------------------------------------------------
# 5. Two GPU forward
# ---------------------------------------------------------
def build_causal_mask(seq_len, device):
    mask = torch.full(
        (1, 1, seq_len, seq_len),
        torch.finfo(DTYPE).min,
        dtype=DTYPE,
        device=device,
    )
    return torch.triu(mask, diagonal=1)


def two_gpu_forward(input_ids):
    seq_len = input_ids.shape[1]

    position_ids = torch.arange(
        seq_len,
        dtype=torch.long,
        device=DEVICE0,
    ).unsqueeze(0)

    attention_mask = build_causal_mask(
        seq_len,
        DEVICE0,
    )

    hidden_states = base.embed_tokens(input_ids)

    for i in range(32):
        layer = base.layers[i]

        if i == 16:
            # Transfer hidden states from GPU 0 to GPU 1.
            # No P2P is assumed; PyTorch handles the device transfer.
            hidden_states = hidden_states.to(DEVICE1)
            position_ids = position_ids.to(DEVICE1)
            attention_mask = attention_mask.to(DEVICE1)

        hidden_states = layer(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
        )[0]

    hidden_states = base.norm(hidden_states)

    logits = model.lm_head(hidden_states)

    return logits


print("\nRunning two GPU inference...")

for seq_len in SEQ_LENGTHS:
    print("\n" + "=" * 70)
    print(f"Two GPU: sequence length = {seq_len}")
    print("=" * 70)

    input_ids = encoded["input_ids"][:, :seq_len].contiguous()

    if input_ids.shape[1] != seq_len:
        raise RuntimeError("Input sequence length mismatch.")

    input_ids = input_ids.to(DEVICE0)

    with torch.inference_mode():
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        start = time.perf_counter()

        dual_logits = two_gpu_forward(input_ids)

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        elapsed = time.perf_counter() - start

        dual_logits = dual_logits.detach().cpu()

    reference = single_results[seq_len]

    diff = reference.float() - dual_logits.float()

    max_abs = diff.abs().max().item()
    mean_abs = diff.abs().mean().item()

    relative_error = (
        torch.linalg.vector_norm(diff)
        /
        torch.linalg.vector_norm(reference.float()).clamp_min(1e-30)
    ).item()

    # Compare the last-token logits separately.
    last_diff = (
        reference[:, -1, :].float()
        -
        dual_logits[:, -1, :].float()
    )

    last_relative_error = (
        torch.linalg.vector_norm(last_diff)
        /
        torch.linalg.vector_norm(
            reference[:, -1, :].float()
        ).clamp_min(1e-30)
    ).item()

    # Compare greedy next-token predictions.
    single_next = reference[:, -1, :].argmax(dim=-1)
    dual_next = dual_logits[:, -1, :].argmax(dim=-1)

    same_token = torch.equal(single_next, dual_next)

    passed = relative_error < 1e-3 and last_relative_error < 1e-3

    print("Logits shape:", tuple(dual_logits.shape))
    print(f"Two GPU time: {elapsed * 1000:.3f} ms")

    print("\nFull logits comparison:")
    print(f"  Max absolute error : {max_abs:.10e}")
    print(f"  Mean absolute error: {mean_abs:.10e}")
    print(f"  Relative error     : {relative_error:.10e}")

    print("\nLast token logits comparison:")
    print(f"  Relative error     : {last_relative_error:.10e}")

    print("\nGreedy next-token comparison:")
    print("  Single GPU token:", single_next.tolist())
    print("  Two GPU token   :", dual_next.tolist())
    print("  Same prediction :", same_token)

    print("\nNumerical result:", "PASS" if passed else "CHECK")

    all_results.append({
        "seq_len": seq_len,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "relative": relative_error,
        "last_relative": last_relative_error,
        "same_token": same_token,
        "passed": passed,
        "dual_ms": elapsed * 1000,
    })

    del input_ids, dual_logits, reference, diff, last_diff
    gc.collect()
    torch.cuda.empty_cache()

# ---------------------------------------------------------
# 6. Final summary
# ---------------------------------------------------------
print("\n" + "=" * 80)
print("FINAL FULL MODEL VALIDATION SUMMARY")
print("=" * 80)

print(
    f"{'Seq Len':>10} "
    f"{'Logits Rel Err':>18} "
    f"{'Last Rel Err':>18} "
    f"{'Same Token':>12} "
    f"{'Result':>10}"
)

for r in all_results:
    print(
        f"{r['seq_len']:>10} "
        f"{r['relative']:>18.6e} "
        f"{r['last_relative']:>18.6e} "
        f"{str(r['same_token']):>12} "
        f"{('PASS' if r['passed'] else 'CHECK'):>10}"
    )

print(
    "\nAll numerical checks passed:",
    all(r["passed"] for r in all_results),
)

print(
    "All greedy predictions identical:",
    all(r["same_token"] for r in all_results),
)

print("=" * 80)
