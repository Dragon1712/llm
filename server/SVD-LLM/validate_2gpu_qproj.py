import os
import time
import torch

MODEL_DIR = "/home/xys/models/SVD-LLM/llama-7b-hf"
SHARD = os.path.join(MODEL_DIR, "pytorch_model-00001-of-00033.bin")
WEIGHT_KEY = "model.layers.0.self_attn.q_proj.weight"

# 固定实验条件
SEED = 42
BATCH_SIZE = 1024
HIDDEN_SIZE = 4096
WARMUP = 3
REPEATS = 10

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

print("=" * 65)
print("Single-GPU vs Dual-GPU q_proj Numerical Validation")
print("=" * 65)

for i in range(2):
    print(f"Logical GPU {i}: {torch.cuda.get_device_name(i)}")

# --------------------------------------------------
# 1. 从模型权重分片读取真实 q_proj
# --------------------------------------------------
print("\n[1/5] Loading real q_proj weight...")

state = torch.load(
    SHARD,
    map_location="cpu",
    weights_only=True
)

assert WEIGHT_KEY in state, (
    f"Cannot find {WEIGHT_KEY}. "
    f"Available keys: {list(state.keys())[:10]}"
)

W = state[WEIGHT_KEY].to(torch.float32).contiguous()
del state

print("Weight shape:", tuple(W.shape))
print("Weight dtype:", W.dtype)

assert tuple(W.shape) == (HIDDEN_SIZE, HIDDEN_SIZE)

# --------------------------------------------------
# 2. 生成固定输入
# --------------------------------------------------
print("\n[2/5] Generating deterministic input...")

generator = torch.Generator(device="cpu")
generator.manual_seed(SEED)

X_cpu = torch.randn(
    BATCH_SIZE,
    HIDDEN_SIZE,
    generator=generator,
    dtype=torch.float32
)

print("Input shape:", tuple(X_cpu.shape))
print("Input seed:", SEED)

# --------------------------------------------------
# 3. 单 GPU：GPU 3 完整矩阵计算
# --------------------------------------------------
print("\n[3/5] Single-GPU computation on physical GPU 3...")

device0 = torch.device("cuda:0")

W_single = W.to(device0)
X_single = X_cpu.to(device0)

with torch.inference_mode():
    for _ in range(WARMUP):
        Y_single = X_single @ W_single.T

    torch.cuda.synchronize(device0)

    start = time.perf_counter()

    for _ in range(REPEATS):
        Y_single = X_single @ W_single.T

    torch.cuda.synchronize(device0)
    single_time = (time.perf_counter() - start) / REPEATS

Y_single_cpu = Y_single.cpu()

print("Single-GPU output:", tuple(Y_single_cpu.shape))
print(f"Single-GPU average time: {single_time * 1000:.3f} ms")

del W_single, X_single, Y_single
torch.cuda.empty_cache()

# --------------------------------------------------
# 4. 双 GPU：按输出维度切分 q_proj 权重
# --------------------------------------------------
print("\n[4/5] Dual-GPU computation on physical GPUs 3 and 5...")

device1 = torch.device("cuda:1")

# W 的形状为 [4096, 4096]
# 按输出维度切成两个 [2048, 4096] 子矩阵
W0 = W[:2048].contiguous().to(device0)
W1 = W[2048:].contiguous().to(device1)

# 两张 GPU 分别接收相同输入
X0 = X_cpu.to(device0)
X1 = X_cpu.to(device1)

def dual_forward():
    with torch.inference_mode():
        Y0 = X0 @ W0.T
        Y1 = X1 @ W1.T

        # 不依赖 GPU P2P，通过 CPU 汇总结果
        Y0_cpu = Y0.cpu()
        Y1_cpu = Y1.cpu()

        return torch.cat([Y0_cpu, Y1_cpu], dim=1)

with torch.inference_mode():
    for _ in range(WARMUP):
        Y_dual_cpu = dual_forward()

    torch.cuda.synchronize(device0)
    torch.cuda.synchronize(device1)

    start = time.perf_counter()

    for _ in range(REPEATS):
        Y_dual_cpu = dual_forward()

    torch.cuda.synchronize(device0)
    torch.cuda.synchronize(device1)

    dual_time = (time.perf_counter() - start) / REPEATS

print("Dual-GPU output:", tuple(Y_dual_cpu.shape))
print(f"Dual-GPU average time: {dual_time * 1000:.3f} ms")

# --------------------------------------------------
# 5. 数值一致性比较
# --------------------------------------------------
print("\n[5/5] Comparing numerical results...")

diff = Y_single_cpu - Y_dual_cpu

max_abs_error = diff.abs().max().item()

relative_error = (
    torch.linalg.vector_norm(diff)
    / torch.linalg.vector_norm(Y_single_cpu)
).item()

mean_abs_error = diff.abs().mean().item()

print("\n" + "=" * 65)
print("VALIDATION RESULTS")
print("=" * 65)

print(f"Maximum absolute error : {max_abs_error:.10e}")
print(f"Mean absolute error    : {mean_abs_error:.10e}")
print(f"Relative error         : {relative_error:.10e}")

print(f"\nSingle-GPU time        : {single_time * 1000:.3f} ms")
print(f"Dual-GPU time          : {dual_time * 1000:.3f} ms")
print(f"Speed ratio (single/dual): {single_time / dual_time:.4f}x")

print("\nOutput shapes equal:",
      Y_single_cpu.shape == Y_dual_cpu.shape)

print("=" * 65)

del W, W0, W1, X_cpu, X0, X1
del Y_single_cpu, Y_dual_cpu, diff

torch.cuda.empty_cache()
