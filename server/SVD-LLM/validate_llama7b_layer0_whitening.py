import os
import gc
import time
import torch
import torch.nn as nn

from utils.model_utils import get_model_from_huggingface


# ============================================================
# 配置
# ============================================================

MODEL_PATH = "/home/xys/models/SVD-LLM/llama-7b-hf"
CALIB_PATH = "./cache/wikitext2_256_2048_3_1.pt"

OUTPUT_DIR = "./tsqr_whitening_experiment"
OUTPUT_PATH = os.path.join(
    OUTPUT_DIR, "llama7b_layer0_whitening.pt"
)

DEVICE = torch.device("cuda:0")

TARGETS = [
    "self_attn.q_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(CALIB_PATH):
        raise FileNotFoundError(CALIB_PATH)

    if os.path.exists(OUTPUT_PATH):
        raise FileExistsError(
            f"输出文件已存在，为避免覆盖实验结果，停止运行：{OUTPUT_PATH}"
        )

    log("加载 256 条校准数据")
    calib_data = torch.load(
        CALIB_PATH,
        map_location="cpu",
        weights_only=False
    )

    assert len(calib_data) == 256

    log(f"校准样本数：{len(calib_data)}")
    log(f"输入形状：{tuple(calib_data[0]['input_ids'].shape)}")

    log("加载 LLaMA-7B，模型暂存 CPU")
    model, tokenizer = get_model_from_huggingface(MODEL_PATH)

    model.eval()
    model.seqlen = 2048

    layers = model.model.layers
    layer0 = layers[0]

    hidden_size = model.config.hidden_size
    assert hidden_size == 4096

    # --------------------------------------------------------
    # 第一步：捕获第 0 层输入
    # --------------------------------------------------------

    log("将 embedding 和第 0 层放到 GPU 0")

    model.model.embed_tokens = model.model.embed_tokens.to(DEVICE)
    layer0 = layer0.to(DEVICE)
    layers[0] = layer0

    nsamples = len(calib_data)
    seqlen = 2048

    # 与原始实现保持相同的数据类型。
    # 隐藏状态保存在 CPU，避免长期占用 GPU 显存。
    inps = torch.empty(
        (nsamples, seqlen, hidden_size),
        dtype=next(model.parameters()).dtype,
        device="cpu"
    )

    cache = {
        "i": 0,
        "attention_mask": [],
        "position_ids": [],
    }

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            idx = cache["i"]

            inps[idx].copy_(inp.detach()[0].cpu())

            cache["attention_mask"].append(
                kwargs["attention_mask"].detach().cpu()
            )

            cache["position_ids"].append(
                kwargs["position_ids"].detach().cpu()
            )

            cache["i"] += 1
            raise ValueError("Captured layer-0 input")

    layers[0] = Catcher(layer0)

    log("开始捕获第 0 层输入")

    for idx, batch in enumerate(calib_data):
        batch = {
            k: v.to(DEVICE)
            for k, v in batch.items()
        }

        try:
            model(**batch)
        except ValueError as e:
            if str(e) != "Captured layer-0 input":
                raise

        if (idx + 1) % 32 == 0:
            log(f"已捕获 {idx + 1}/{nsamples} 条样本")

    assert cache["i"] == nsamples

    layers[0] = layer0

    attention_masks = torch.cat(
        cache["attention_mask"], dim=0
    )

    position_ids = torch.cat(
        cache["position_ids"], dim=0
    )

    # 后续不再需要完整模型的其他部分。
    model.model.embed_tokens = model.model.embed_tokens.cpu()

    gc.collect()
    torch.cuda.empty_cache()

    log("第 0 层输入捕获完成")

    # --------------------------------------------------------
    # 第二步：对 q_proj、up_proj、down_proj 计算 Gram 矩阵
    # --------------------------------------------------------

    log("准备第 0 层三个目标 Linear")

    layer0 = layer0.to(DEVICE)
    subset = dict(layer0.named_modules())

    target_modules = {}

    for name in TARGETS:
        if name not in subset:
            raise KeyError(
                f"没有找到目标模块：{name}，"
                f"实际模块名称：{list(subset.keys())}"
            )

        module = subset[name]

        if not isinstance(module, nn.Linear):
            raise TypeError(f"{name} 不是 nn.Linear")

        target_modules[name] = module

        log(
            f"{name}: weight={tuple(module.weight.shape)}, "
            f"input_dim={module.in_features}"
        )

    # 每个目标层使用独立的 FP32 累积矩阵。
    gram = {}

    for name, module in target_modules.items():
        gram[name] = torch.zeros(
            (module.in_features, module.in_features),
            dtype=torch.float32,
            device=DEVICE
        )

    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            x = inputs[0].detach().float()

            if x.dim() == 2:
                x = x.unsqueeze(0)

            # 完全遵循原始 SVD-LLM 的计算方式：
            # X^T X，再沿 batch 维度求和。
            adds = torch.matmul(
                x.transpose(1, 2), x
            )

            gram[name].add_(adds.sum(dim=0))

            del x, adds

        return hook

    for name, module in target_modules.items():
        handles.append(
            module.register_forward_hook(make_hook(name))
        )

    log("开始执行第 0 层真实前向传播")

    with torch.no_grad():
        for j in range(nsamples):
            hidden = inps[j].unsqueeze(0).to(DEVICE)

            mask = attention_masks[j].unsqueeze(0).to(DEVICE)
            pos = position_ids[j].unsqueeze(0).to(DEVICE)

            _ = layer0(
                hidden,
                attention_mask=mask,
                position_ids=pos
            )[0]

            del hidden, mask, pos

            if (j + 1) % 32 == 0:
                torch.cuda.synchronize()
                log(f"已处理 {j + 1}/{nsamples} 条样本")

    for handle in handles:
        handle.remove()

    torch.cuda.synchronize()

    log("三个目标层的 Gram 矩阵计算完成")

    # --------------------------------------------------------
    # 第三步：Cholesky 分解
    # --------------------------------------------------------

    profiling = {}

    for name in TARGETS:
        log(f"开始 Cholesky：{name}")

        H = gram[name].double()

        try:
            L = torch.linalg.cholesky(H)

        except RuntimeError:
            log(f"{name} Cholesky 失败，执行原始算法的修正策略")

            eigenvalues = torch.linalg.eigvalsh(H)

            shift = (-eigenvalues[0] + 1e-6).clamp_min(1e-6)

            H = H + shift * torch.eye(
                H.shape[0],
                dtype=H.dtype,
                device=H.device
            )

            L = torch.linalg.cholesky(H)

            del eigenvalues, shift

        profiling[name] = L.cpu()

        log(
            f"{name} Cholesky 成功，"
            f"shape={tuple(L.shape)}, "
            f"dtype={L.dtype}"
        )

        del H, L, gram[name]
        gc.collect()
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 第四步：保存独立实验结果
    # --------------------------------------------------------

    result = {
        "model": "llama-7b",
        "layer": 0,
        "dataset": "wikitext2",
        "nsamples": nsamples,
        "seqlen": seqlen,
        "profiling_mat": profiling,
    }

    torch.save(result, OUTPUT_PATH)

    log("=" * 60)
    log("实验完成")
    log(f"结果文件：{OUTPUT_PATH}")

    for name, L in profiling.items():
        log(f"{name}: {tuple(L.shape)}, {L.dtype}")

    log("=" * 60)


if __name__ == "__main__":
    main()
