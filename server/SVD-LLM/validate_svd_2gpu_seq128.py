import os
import gc
import torch
import traceback

from transformers.models.llama.modeling_llama import LlamaForCausalLM

CHECKPOINT = (
    "/home/xys/models/SVD-LLM/step2_diagnostic/"
    "_home_xys_models_SVD_LLM_llama_7b_hf_whitening_then_update_0.8.pt"
)

# CUDA_VISIBLE_DEVICES=3,5 后：
# cuda:0 对应物理 GPU 3
# cuda:1 对应物理 GPU 5
DEVICE_SINGLE = torch.device("cuda:0")
DEVICE_0 = torch.device("cuda:0")
DEVICE_1 = torch.device("cuda:1")

SEQ_LEN = 128
SEED = 20261212


def load_model():
    print("加载 checkpoint（CPU mmap）...", flush=True)
    ckpt = torch.load(
        CHECKPOINT,
        map_location="cpu",
        mmap=True,
        weights_only=False
    )
    model = ckpt["model"]
    del ckpt
    model.eval()
    return model


def print_gpu_memory():
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        print(
            f"GPU{i}: allocated={allocated:.2f} GB, "
            f"reserved={reserved:.2f} GB",
            flush=True
        )


@torch.inference_mode()
def single_gpu_forward(model, input_ids):
    print("\n========== 单 GPU 前向计算 ==========", flush=True)

    model = model.to(DEVICE_SINGLE)
    model.eval()

    ids = input_ids.to(DEVICE_SINGLE)

    outputs = model(
        input_ids=ids,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True
    )

    logits = outputs.logits.detach().float().cpu()

    del outputs, ids
    model.to("cpu")
    torch.cuda.synchronize(DEVICE_SINGLE)
    torch.cuda.empty_cache()

    print("单 GPU Logits shape:", tuple(logits.shape), flush=True)
    print_gpu_memory()
    return logits


@torch.inference_mode()
def two_gpu_forward(model, input_ids):
    print("\n========== 双 GPU 分层前向计算 ==========", flush=True)

    base = model.model
    layers = base.layers

    # Embedding 和前 16 层放在 GPU 3
    base.embed_tokens.to(DEVICE_0)
    for i in range(16):
        layers[i].to(DEVICE_0)

    # 后 16 层、最终 LayerNorm、LM Head 放在 GPU 5
    for i in range(16, 32):
        layers[i].to(DEVICE_1)

    base.norm.to(DEVICE_1)
    model.lm_head.to(DEVICE_1)

    model.eval()

    ids = input_ids.to(DEVICE_0)
    hidden_states = base.embed_tokens(ids)

    batch_size, seq_length = ids.shape
    position_ids = torch.arange(
        seq_length, dtype=torch.long, device=DEVICE_0
    ).unsqueeze(0)

    # 使用 Transformers 4.35.2 中 LlamaModel.forward
    # 实际采用的因果掩码构造函数
    from transformers.models.llama.modeling_llama import (
        _prepare_4d_causal_attention_mask
    )

    attention_mask = _prepare_4d_causal_attention_mask(
        None,
        (batch_size, seq_length),
        hidden_states,
        0
    )

    for i in range(32):
        if i == 16:
            hidden_states = hidden_states.to(DEVICE_1)
            position_ids = position_ids.to(DEVICE_1)
            attention_mask = attention_mask.to(DEVICE_1)

        hidden_states = layers[i](
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_attentions=False
        )[0]

        if i in [0, 15, 16, 31]:
            print(
                f"完成 Layer {i:02d}, "
                f"hidden_states={tuple(hidden_states.shape)}, "
                f"device={hidden_states.device}",
                flush=True
            )

    hidden_states = base.norm(hidden_states)
    logits = model.lm_head(hidden_states).float().cpu()

    torch.cuda.synchronize(DEVICE_0)
    torch.cuda.synchronize(DEVICE_1)

    del ids, hidden_states, position_ids, attention_mask
    print("双 GPU Logits shape:", tuple(logits.shape), flush=True)
    print_gpu_memory()

    return logits


def compare_logits(a, b):
    print("\n========== Logits 数值比较 ==========", flush=True)

    diff = (a - b).abs()

    max_abs = diff.max().item()
    mean_abs = diff.mean().item()

    denominator = torch.linalg.vector_norm(a).item()
    relative_error = (
        torch.linalg.vector_norm(diff).item() / denominator
        if denominator != 0 else float("inf")
    )

    print(f"Max absolute error : {max_abs:.10e}")
    print(f"Mean absolute error: {mean_abs:.10e}")
    print(f"Relative error     : {relative_error:.10e}")

    single_last = a[:, -1, :]
    dual_last = b[:, -1, :]
    last_diff = (single_last - dual_last).abs()

    print(f"Last token max error : {last_diff.max().item():.10e}")
    print(
        "Single GPU next token:",
        single_last.argmax(dim=-1).tolist()
    )
    print(
        "Dual GPU next token  :",
        dual_last.argmax(dim=-1).tolist()
    )

    same_token = torch.equal(
        single_last.argmax(dim=-1),
        dual_last.argmax(dim=-1)
    )

    passed = (
        max_abs < 1e-4
        and relative_error < 1e-5
        and same_token
    )

    print("\n验证结果:", "PASS" if passed else "CHECK")
    return passed


def main():
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 2

    print("PyTorch:", torch.__version__)
    print("GPU 数量:", torch.cuda.device_count())
    print("GPU 0:", torch.cuda.get_device_name(0))
    print("GPU 1:", torch.cuda.get_device_name(1))

    torch.manual_seed(SEED)
    input_ids = torch.randint(
        low=0,
        high=32000,
        size=(1, SEQ_LEN),
        dtype=torch.long
    )

    print("\n输入 token shape:", tuple(input_ids.shape))
    print("随机种子:", SEED)

    # 第一阶段：单 GPU
    model = load_model()
    print("参数 dtype:", next(model.parameters()).dtype)
    print("参数量:", sum(p.numel() for p in model.parameters()))

    logits_single = single_gpu_forward(model, input_ids)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 第二阶段：重新加载 checkpoint，双 GPU
    model = load_model()
    logits_dual = two_gpu_forward(model, input_ids)

    # 第三阶段：比较
    assert logits_single.shape == logits_dual.shape

    passed = compare_logits(logits_single, logits_dual)

    print("\n========== 最终结果 ==========")
    print("SVD 压缩模型双 GPU 数值验证:", "PASS" if passed else "CHECK")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n========== 实验发生异常 ==========")
        traceback.print_exc()
        raise
