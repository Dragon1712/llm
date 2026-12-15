import gc
import time
import torch
import torch.nn as nn

from utils.model_utils import get_model_from_huggingface
from utils.data_utils import get_loaders

torch.set_grad_enabled(False)

MODEL_PATH = "/home/xys/models/SVD-LLM/llama-7b-hf"
PROFILE_PATH = "/home/xys/models/SVD-LLM/step2/_home_xys_models_SVD_LLM_llama_7b_hf_profiling_wikitext2_256_0.pt"

DEV = torch.device("cuda:0")
NSAMPLES = 256
VAL_NSAMPLES = 16
SEQLEN = 2048
MICRO_BATCH = 2
RATIO = 0.8

def capture_layer_inputs(model, loader, label):
    """捕获指定数据集经过Embedding后的第0层输入。"""
    layer = model.model.layers[0]

    inps = torch.zeros(
        (len(loader), SEQLEN, model.config.hidden_size),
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
            i = cache["i"]
            inps[i] = inp.detach().cpu()
            cache["i"] += 1

            if cache["attention_mask"] is None:
                cache["attention_mask"] = kwargs["attention_mask"].detach().cpu()
                cache["position_ids"] = kwargs["position_ids"].detach().cpu()

            raise ValueError("CAPTURE_COMPLETE")

    model.model.layers[0] = Catcher(layer)

    for batch in loader:
        try:
            model(batch[0].to(DEV))
        except ValueError as e:
            if str(e) != "CAPTURE_COMPLETE":
                raise

    model.model.layers[0] = layer

    assert cache["i"] == len(loader), (
        f"{label}: expected {len(loader)}, got {cache['i']}"
    )

    print(
        f"{label}: captured {cache['i']} samples, "
        f"input shape={tuple(inps.shape)}"
    )

    return inps, cache["attention_mask"], cache["position_ids"]


def collect_xy(layer, inps, attention_mask, position_ids, label,
               truc_v, truc_sigma):
    """收集q_proj的X和真实输出Y。"""
    q_proj = layer.self_attn.q_proj
    x_chunks = []
    y_chunks = []

    def hook_fn(module, inputs, output):
        inp = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        out = output.detach().reshape(-1, output.shape[-1])

        x = (inp @ truc_v.T) @ truc_sigma

        x_chunks.append(x.cpu().float())
        y_chunks.append(out.cpu().float())

    handle = q_proj.register_forward_hook(hook_fn)

    for start in range(0, inps.shape[0], MICRO_BATCH):
        end = min(start + MICRO_BATCH, inps.shape[0])
        bs = end - start

        hidden = inps[start:end].to(DEV)
        mask = attention_mask.expand(
            bs, *attention_mask.shape[1:]
        ).to(DEV)
        pos = position_ids.expand(
            bs, *position_ids.shape[1:]
        ).to(DEV)

        layer(
            hidden,
            attention_mask=mask,
            position_ids=pos
        )

        del hidden, mask, pos

    handle.remove()

    X = torch.cat(x_chunks, dim=0).contiguous()
    Y = torch.cat(y_chunks, dim=0).contiguous()

    del x_chunks, y_chunks
    gc.collect()

    print(f"{label}: X={tuple(X.shape)}, Y={tuple(Y.shape)}")
    return X, Y


def relative_error(pred, target):
    return (
        torch.linalg.norm(pred - target)
        / torch.linalg.norm(target)
    ).item()


def evaluate_set(label, X, Y, truc_u, solution):
    """比较截断前后及Local Update后的局部输出误差。"""
    Xg = X.to(DEV)
    Yg = Y.to(DEV)

    # 原始q_proj：Y就是原始权重实际产生的输出
    original_error = 0.0

    # Whitening-SVD截断后的输出
    pred_truncated = Xg @ truc_u.T
    truncated_error = relative_error(pred_truncated, Yg)

    # 使用校准集求得的Local Update解
    pred_updated = Xg @ solution.to(Xg.device)
    updated_error = relative_error(pred_updated, Yg)

    print(f"\n========== {label} ==========")
    print(f"Original relative error:       {original_error:.10e}")
    print(f"Whitening-SVD relative error:  {truncated_error:.10e}")
    print(f"Local Update relative error:   {updated_error:.10e}")

    del Xg, Yg, pred_truncated, pred_updated
    torch.cuda.empty_cache()

    return truncated_error, updated_error


print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

# 1. 加载模型
print("\n[1/6] Loading model...")
model, tokenizer = get_model_from_huggingface(MODEL_PATH)
model = model.eval().float()

model.model.embed_tokens = model.model.embed_tokens.to(DEV)
layer = model.model.layers[0].to(DEV)

# 2. 加载两组数据
print("\n[2/6] Loading calibration and validation data...")

train_loader, _ = get_loaders(
    "wikitext2",
    nsamples=NSAMPLES,
    seed=0,
    tokenizer=tokenizer,
    seqlen=SEQLEN
)

val_loader, _ = get_loaders(
    "wikitext2",
    nsamples=VAL_NSAMPLES,
    seed=1,
    tokenizer=tokenizer,
    seqlen=SEQLEN
)

print("Calibration samples:", len(train_loader))
print("Validation samples:", len(val_loader))

# 3. 加载原始Step2使用的profiling矩阵
print("\n[3/6] Loading profiling matrix...")
profiling_mat = torch.load(
    PROFILE_PATH,
    map_location="cpu",
    weights_only=False
)

scaling = profiling_mat[0]["self_attn.q_proj"].float()
scaling_inv = torch.linalg.inv(scaling)

# 4. 构造与Step2一致的截断SVD
print("\n[4/6] Building truncated SVD...")

W = layer.self_attn.q_proj.weight.detach().clone()
W_scale = W @ scaling.to(DEV)

U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)

m, n = W.shape
rank = int(m * n * RATIO / (m + n))

truc_u = U[:, :rank]
truc_s = S[:rank]
truc_v = VT[:rank, :] @ scaling_inv.to(DEV)
truc_sigma = torch.diag(truc_s)

print("Weight shape:", tuple(W.shape))
print("Retained rank:", rank)

# 5. 收集两组数据的真实X/Y
print("\n[5/6] Capturing layer inputs and q_proj outputs...")

train_inps, train_mask, train_pos = capture_layer_inputs(
    model, train_loader, "Calibration"
)

val_inps, val_mask, val_pos = capture_layer_inputs(
    model, val_loader, "Validation"
)

X_train, Y_train = collect_xy(
    layer, train_inps, train_mask, train_pos,
    "Calibration", truc_v, truc_sigma
)

X_val, Y_val = collect_xy(
    layer, val_inps, val_mask, val_pos,
    "Validation", truc_v, truc_sigma
)

assert X_train.shape[0] == NSAMPLES * SEQLEN
assert X_val.shape[0] == VAL_NSAMPLES * SEQLEN

# 6. 只使用校准集求解Local Update
print("\n[6/6] Solving Local Update using calibration data only...")

t0 = time.time()

solution = torch.linalg.lstsq(
    X_train,
    Y_train,
    driver="gels"
).solution

print("Solver time: %.2f seconds" % (time.time() - t0))
print("Solution shape:", tuple(solution.shape))

# 在两组数据上分别评估
train_trunc, train_updated = evaluate_set(
    "CALIBRATION SET",
    X_train, Y_train, truc_u, solution
)

val_trunc, val_updated = evaluate_set(
    "INDEPENDENT VALIDATION SET",
    X_val, Y_val, truc_u, solution
)

print("\n\n========== GENERALIZATION SUMMARY ==========")
print(f"Calibration: truncated={train_trunc:.10e}, updated={train_updated:.10e}")
print(f"Validation:  truncated={val_trunc:.10e}, updated={val_updated:.10e}")

print("\nLocal Update improvement on calibration:")
print(f"{(train_trunc - train_updated) / train_trunc * 100:.6f}%")

print("\nLocal Update improvement on validation:")
print(f"{(val_trunc - val_updated) / val_trunc * 100:.6f}%")

print("\n============================================")
print("Experiment completed.")
