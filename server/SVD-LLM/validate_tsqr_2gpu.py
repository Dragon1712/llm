import time
import torch

assert torch.cuda.is_available()
assert torch.cuda.device_count() >= 2

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

device0 = torch.device("cuda:0")
device1 = torch.device("cuda:1")

m, n, k = 4096, 256, 128
assert m // 2 >= n

print("=" * 65)
print("Independent single-GPU vs two-GPU TSQR-SVD validation")
print("=" * 65)
print("GPU 0:", torch.cuda.get_device_name(0))
print("GPU 1:", torch.cuda.get_device_name(1))
print("Matrix:", (m, n), "Rank:", k, "dtype: float32")

# 固定同一个输入矩阵，保证两种算法使用完全相同的数据
W_cpu = torch.randn(m, n, dtype=torch.float32)
W0_cpu = W_cpu[:m // 2].contiguous()
W1_cpu = W_cpu[m // 2:].contiguous()

# ==========================================================
# A. 单 GPU 完整 SVD 基准
# ==========================================================
print("\n[A] Single-GPU SVD")

W_single = W_cpu.to(device0)

torch.cuda.reset_peak_memory_stats(device0)
torch.cuda.synchronize()
t0 = time.perf_counter()

U, S, VT = torch.linalg.svd(
    W_single, full_matrices=False
)

single_recon = (
    U[:, :k] * S[:k]
) @ VT[:k, :]

torch.cuda.synchronize()
single_time = time.perf_counter() - t0
single_peak = torch.cuda.max_memory_allocated(device0)

single_recon_cpu = single_recon.cpu()
single_s_cpu = S.cpu()

print("Single SVD time:", round(single_time, 4), "seconds")
print("GPU 0 peak:", round(single_peak / 1024**3, 3), "GiB")

del W_single, U, S, VT, single_recon
torch.cuda.empty_cache()

# ==========================================================
# B. 双 GPU TSQR + 小矩阵 SVD
# ==========================================================
print("\n[B] Two-GPU TSQR-SVD")

W0 = W0_cpu.to(device0)
W1 = W1_cpu.to(device1)

torch.cuda.reset_peak_memory_stats(device0)
torch.cuda.reset_peak_memory_stats(device1)

torch.cuda.synchronize()
t0 = time.perf_counter()

# 第一级：两张 GPU 分别对自己的行块执行 QR
Q0, R0 = torch.linalg.qr(W0, mode="reduced")
Q1, R1 = torch.linalg.qr(W1, mode="reduced")

# 第二级：汇总两个 R 矩阵
R_stack = torch.cat([R0, R1.to(device0)], dim=0)

# 对小矩阵再次 QR
Q2, R2 = torch.linalg.qr(R_stack, mode="reduced")

# 只对最终的小矩阵执行 SVD
Ur, Sr, VTr = torch.linalg.svd(
    R2, full_matrices=False
)

# 恢复两块对应的左奇异向量
C0 = Q2[:n, :] @ Ur
C1 = Q2[n:, :] @ Ur

U0 = Q0 @ C0
U1 = Q1 @ C1.to(device1)

# 两张 GPU 分别恢复低秩矩阵
recon0 = (
    U0[:, :k] * Sr[:k]
) @ VTr[:k, :]

# 将奇异值和右奇异向量传到 GPU 1
Sr1 = Sr[:k].to(device1)
VTr1 = VTr[:k, :].to(device1)

recon1 = (
    U1[:, :k] * Sr1
) @ VTr1

torch.cuda.synchronize()
two_gpu_time = time.perf_counter() - t0

two_gpu_peak0 = torch.cuda.max_memory_allocated(device0)
two_gpu_peak1 = torch.cuda.max_memory_allocated(device1)

two_recon_cpu = torch.cat([
    recon0.cpu(),
    recon1.cpu()
], dim=0)

two_s_cpu = Sr.cpu()

print("Two-GPU TSQR time:", round(two_gpu_time, 4), "seconds")
print("GPU 0 peak:", round(two_gpu_peak0 / 1024**3, 3), "GiB")
print("GPU 1 peak:", round(two_gpu_peak1 / 1024**3, 3), "GiB")

# ==========================================================
# C. 数值一致性比较
# ==========================================================
print("\n[C] Numerical comparison")

singular_rel = (
    torch.linalg.norm(single_s_cpu - two_s_cpu)
    / torch.linalg.norm(single_s_cpu)
).item()

recon_rel = (
    torch.linalg.norm(single_recon_cpu - two_recon_cpu)
    / torch.linalg.norm(single_recon_cpu)
).item()

single_error = (
    torch.linalg.norm(W_cpu - single_recon_cpu)
    / torch.linalg.norm(W_cpu)
).item()

two_error = (
    torch.linalg.norm(W_cpu - two_recon_cpu)
    / torch.linalg.norm(W_cpu)
).item()

print("Singular-value relative error:", singular_rel)
print("Reconstruction relative difference:", recon_rel)
print("Single-GPU relative approximation error:", single_error)
print("Two-GPU relative approximation error:", two_error)

print("\n[D] Summary")
print("Single-GPU time:", round(single_time, 4), "s")
print("Two-GPU time:", round(two_gpu_time, 4), "s")
print("Speedup:", round(single_time / two_gpu_time, 4), "x")

print("\nExperiment completed.")
