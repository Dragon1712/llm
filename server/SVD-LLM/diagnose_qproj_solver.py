import os
import gc
import time
import torch
import torch.nn as nn

from utils.model_utils import get_model_from_huggingface
from utils.data_utils import get_loaders

torch.set_grad_enabled(False)
torch.manual_seed(42)

MODEL_PATH = "/home/xys/models/SVD-LLM/llama-7b-hf"
PROFILE_PATH = "/home/xys/models/SVD-LLM/step2/_home_xys_models_SVD_LLM_llama_7b_hf_profiling_wikitext2_256_0.pt"

DEV = torch.device("cuda:0")
MICRO_BATCH = 2
NSAMPLES = 16
SEQLEN = 2048
RATIO = 0.8

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

# --------------------------------------------------
# 1. 加载模型，与 Step2 保持一致
# --------------------------------------------------
print("\n[1/7] Loading model...")
model, tokenizer = get_model_from_huggingface(MODEL_PATH)
model = model.eval().float()

# --------------------------------------------------
# 2. 加载完全相同的16条校准样本
# --------------------------------------------------
print("\n[2/7] Loading calibration data...")
dataloader, _ = get_loaders(
    "wikitext2",
    nsamples=NSAMPLES,
    seed=0,
    tokenizer=tokenizer,
    seqlen=SEQLEN
)

print("Calibration samples:", len(dataloader))
print("First input shape:", tuple(dataloader[0][0].shape))

# --------------------------------------------------
# 3. 加载 Step2 使用的 profiling 矩阵
# --------------------------------------------------
print("\n[3/7] Loading profiling matrix...")
profiling_mat = torch.load(
    PROFILE_PATH,
    map_location="cpu",
    weights_only=False
)

scaling = profiling_mat[0]["self_attn.q_proj"].float()
print("Scaling matrix shape:", tuple(scaling.shape))
print("Scaling matrix dtype:", scaling.dtype)

# --------------------------------------------------
# 4. 捕获第0层输入
# --------------------------------------------------
print("\n[4/7] Capturing layer-0 inputs...")

model.model.embed_tokens = model.model.embed_tokens.to(DEV)
layer = model.model.layers[0].to(DEV)

inps = torch.zeros(
    (NSAMPLES, SEQLEN, model.config.hidden_size),
    dtype=torch.float32,
    device="cpu"
)

cache = {
    "i": 0,
    "attention_mask": None,
    "position_ids": None
}

class Catcher(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, inp, **kwargs):
        idx = cache["i"]
        inps[idx] = inp.detach().cpu()
        cache["i"] += 1

        if cache["attention_mask"] is None:
            cache["attention_mask"] = kwargs["attention_mask"].detach().cpu()
            cache["position_ids"] = kwargs["position_ids"].detach().cpu()

        raise ValueError("Stop after capturing layer-0 input")

original_layer = model.model.layers[0]
model.model.layers[0] = Catcher(original_layer)

for batch in dataloader:
    try:
        model(batch[0].to(DEV))
    except ValueError as e:
        if str(e) != "Stop after capturing layer-0 input":
            raise

model.model.layers[0] = original_layer

assert cache["i"] == NSAMPLES, (
    f"Expected {NSAMPLES} samples, got {cache['i']}"
)

attention_mask = cache["attention_mask"]
position_ids = cache["position_ids"]

print("Captured inputs:", tuple(inps.shape))
print("Attention mask:", tuple(attention_mask.shape))
print("Position ids:", tuple(position_ids.shape))

# --------------------------------------------------
# 5. 构造与 Step2 一致的 Whitening-SVD 截断矩阵
# --------------------------------------------------
print("\n[5/7] Building truncated SVD matrices...")

q_proj = layer.self_attn.q_proj
W = q_proj.weight.detach().clone()

scaling_inv = torch.linalg.inv(scaling)

W_scale = W @ scaling.to(DEV)
U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)

m, n = W.shape
rank = int(m * n * RATIO / (m + n))

truc_s = S[:rank]
truc_u = U[:, :rank]
truc_v = VT[:rank, :] @ scaling_inv.to(DEV)
truc_sigma = torch.diag(truc_s)

print("Original weight:", tuple(W.shape))
print("Retained rank:", rank)

# --------------------------------------------------
# 6. 收集真实 q_proj 的 X 和 Y
# --------------------------------------------------
print("\n[6/7] Collecting q_proj X and Y...")

x_chunks = []
y_chunks = []

def hook_fn(module, inputs, output):
    inp = inputs[0].detach()
    out = output.detach()

    inp = inp.reshape(-1, inp.shape[-1])
    out = out.reshape(-1, out.shape[-1])

    # 与 Step2 的矩阵构造保持一致
    x = (inp @ truc_v.T) @ truc_sigma

    x_chunks.append(x.cpu().float())
    y_chunks.append(out.cpu().float())

handle = q_proj.register_forward_hook(hook_fn)

for start in range(0, NSAMPLES, MICRO_BATCH):
    end = min(start + MICRO_BATCH, NSAMPLES)

    hidden = inps[start:end].to(DEV)

    # 所有样本的 mask 和 position_ids 相同，
    # 因此扩展到当前 micro-batch。
    mask = attention_mask.expand(
        end - start, *attention_mask.shape[1:]
    ).to(DEV)

    pos = position_ids.expand(
        end - start, *position_ids.shape[1:]
    ).to(DEV)

    layer(
        hidden,
        attention_mask=mask,
        position_ids=pos
    )

    del hidden, mask, pos
    torch.cuda.empty_cache()

handle.remove()

X = torch.cat(x_chunks, dim=0).contiguous()
Y = torch.cat(y_chunks, dim=0).contiguous()

del x_chunks, y_chunks
gc.collect()

print("X shape:", tuple(X.shape))
print("Y shape:", tuple(Y.shape))
print("X dtype:", X.dtype)
print("Y dtype:", Y.dtype)

assert X.shape[0] == NSAMPLES * SEQLEN
assert X.shape[1] == rank
assert Y.shape[0] == NSAMPLES * SEQLEN

# --------------------------------------------------
# 7. CPU / GPU 最小二乘对照
# --------------------------------------------------
print("\n[7/7] Solving least squares...")

print("\nCPU solve begins...")
t0 = time.time()

solution_cpu = torch.linalg.lstsq(
    X,
    Y,
    driver="gels"
).solution

cpu_time = time.time() - t0
print("CPU solve time: %.2f seconds" % cpu_time)

print("\nGPU solve begins...")
torch.cuda.synchronize()
t0 = time.time()

X_gpu = X.to(DEV)
Y_gpu = Y.to(DEV)

solution_gpu = torch.linalg.lstsq(
    X_gpu,
    Y_gpu
).solution

torch.cuda.synchronize()
gpu_time = time.time() - t0

print("GPU solve time: %.2f seconds" % gpu_time)

# --------------------------------------------------
# 8. 比较解和残差
# --------------------------------------------------
print("\nComparing solutions...")

solution_cpu_gpu = solution_cpu.to(DEV)

solution_diff = torch.linalg.norm(
    solution_cpu_gpu - solution_gpu
) / torch.linalg.norm(solution_gpu)

residual_cpu = torch.linalg.norm(
    X_gpu @ solution_cpu_gpu - Y_gpu
) / torch.linalg.norm(Y_gpu)

residual_gpu = torch.linalg.norm(
    X_gpu @ solution_gpu - Y_gpu
) / torch.linalg.norm(Y_gpu)

print("\n========== FINAL RESULTS ==========")
print("X shape:", tuple(X.shape))
print("Y shape:", tuple(Y.shape))
print("Rank:", rank)
print("CPU solve time: %.2f s" % cpu_time)
print("GPU solve time: %.2f s" % gpu_time)
print("CPU/GPU solution relative difference: %.8e" % solution_diff.item())
print("CPU solution relative residual:       %.8e" % residual_cpu.item())
print("GPU solution relative residual:       %.8e" % residual_gpu.item())
print("===================================")

print("\nDiagnostic completed successfully.")
