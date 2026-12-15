import os
import gc
import traceback

import torch
import torch.nn.functional as F

from transformers.models.llama.modeling_llama import (
    _prepare_4d_causal_attention_mask
)

CHECKPOINT = (
    "/home/xys/models/SVD-LLM/step2_diagnostic/"
    "_home_xys_models_SVD_LLM_llama_7b_hf_whitening_then_update_0.8.pt"
)

DEVICE_0 = torch.device("cuda:0")  # 物理 GPU 3
DEVICE_1 = torch.device("cuda:1")  # 物理 GPU 5

SEQ_LEN = 128
BATCH_SIZE = 1
SEED = 20261212
LEARNING_RATE = 1e-5


def print_memory(title):
    print(f"\n========== {title} ==========", flush=True)

    for i in range(2):
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        peak_allocated = torch.cuda.max_memory_allocated(i) / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved(i) / 1024**3

        print(
            f"GPU{i}: "
            f"allocated={allocated:.2f} GB, "
            f"reserved={reserved:.2f} GB, "
            f"peak_allocated={peak_allocated:.2f} GB, "
            f"peak_reserved={peak_reserved:.2f} GB",
            flush=True
        )


def load_model_and_tokenizer():
    print("正在从 CPU mmap 加载 checkpoint...", flush=True)

    ckpt = torch.load(
        CHECKPOINT,
        map_location="cpu",
        mmap=True,
        weights_only=False
    )

    model = ckpt["model"]
    tokenizer = ckpt["tokenizer"]

    del ckpt
    gc.collect()

    print("模型类型:", type(model).__name__, flush=True)
    print("Tokenizer 类型:", type(tokenizer).__name__, flush=True)
    print("参数 dtype:", next(model.parameters()).dtype, flush=True)
    print(
        "模型参数量:",
        sum(p.numel() for p in model.parameters()),
        flush=True
    )

    return model, tokenizer


def make_real_text_input(tokenizer):
    # 使用真实文本构造语言模型输入，而不是随机 token。
    text = (
        "Large language models learn to understand and generate text. "
        "The transformer architecture uses attention mechanisms to "
        "process sequences of tokens. "
    ) * 30

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=SEQ_LEN,
        add_special_tokens=True
    )

    input_ids = encoded["input_ids"]

    # 确保输入长度严格为 128。
    if input_ids.shape[1] < SEQ_LEN:
        repeats = (SEQ_LEN + input_ids.shape[1] - 1) // input_ids.shape[1]
        input_ids = input_ids.repeat(1, repeats)[:, :SEQ_LEN]

    input_ids = input_ids[:, :SEQ_LEN].contiguous()

    assert input_ids.shape == (BATCH_SIZE, SEQ_LEN)

    print("\n========== 输入数据 ==========", flush=True)
    print("输入来源: Tokenizer 编码的真实文本")
    print("Input IDs shape:", tuple(input_ids.shape))
    print("Sequence Length:", SEQ_LEN)

    return input_ids


def distribute_model(model):
    print("\n========== 分配模型到两张 GPU ==========", flush=True)

    base = model.model

    # GPU 3：Embedding + Layer 0~15
    base.embed_tokens.to(DEVICE_0)

    for i in range(16):
        base.layers[i].to(DEVICE_0)

    # GPU 5：Layer 16~31 + Final Norm + LM Head
    for i in range(16, 32):
        base.layers[i].to(DEVICE_1)

    base.norm.to(DEVICE_1)
    model.lm_head.to(DEVICE_1)

    # 检查所有参数都已放到两张 GPU。
    device_counts = {"cuda:0": 0, "cuda:1": 0, "other": 0}

    for p in model.parameters():
        if p.device == DEVICE_0:
            device_counts["cuda:0"] += p.numel()
        elif p.device == DEVICE_1:
            device_counts["cuda:1"] += p.numel()
        else:
            device_counts["other"] += p.numel()

    print("GPU 3 参数量:", device_counts["cuda:0"])
    print("GPU 5 参数量:", device_counts["cuda:1"])
    print("其他设备参数量:", device_counts["other"])

    assert device_counts["other"] == 0
    assert device_counts["cuda:0"] > 0
    assert device_counts["cuda:1"] > 0

    return base


def get_gradient_statistics(parameters, device_name):
    grad_norm_sq = 0.0
    tensors_with_grad = 0
    tensors_with_nonzero_grad = 0
    max_abs_grad = 0.0

    for p in parameters:
        if p.grad is None:
            continue

        g = p.grad.detach()
        tensors_with_grad += 1

        current_max = g.abs().max().item()
        max_abs_grad = max(max_abs_grad, current_max)

        if current_max > 0:
            tensors_with_nonzero_grad += 1

        grad_norm_sq += torch.sum(g.float() * g.float()).item()

    print(
        f"{device_name}: "
        f"有梯度参数张量={tensors_with_grad}, "
        f"非零梯度张量={tensors_with_nonzero_grad}, "
        f"梯度 L2 Norm={grad_norm_sq ** 0.5:.8e}, "
        f"Max |Grad|={max_abs_grad:.8e}",
        flush=True
    )

    return (
        tensors_with_grad > 0
        and tensors_with_nonzero_grad > 0
        and grad_norm_sq > 0
    )


def main():
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() >= 2

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    print("PyTorch:", torch.__version__)
    print("GPU 0:", torch.cuda.get_device_name(0))
    print("GPU 1:", torch.cuda.get_device_name(1))
    print("Batch Size:", BATCH_SIZE)
    print("Sequence Length:", SEQ_LEN)
    print("Learning Rate:", LEARNING_RATE)

    model, tokenizer = load_model_and_tokenizer()
    input_ids = make_real_text_input(tokenizer)

    base = distribute_model(model)
    model.train()

    # 确保所有参数都参与梯度计算。
    for p in model.parameters():
        p.requires_grad_(True)

    # 收集两张 GPU 上的参数。
    params_gpu0 = [
        p for p in model.parameters() if p.device == DEVICE_0
    ]
    params_gpu1 = [
        p for p in model.parameters() if p.device == DEVICE_1
    ]

    all_params = params_gpu0 + params_gpu1

    print("\nGPU 3 参数张量数量:", len(params_gpu0))
    print("GPU 5 参数张量数量:", len(params_gpu1))
    print("可训练参数总量:", sum(p.numel() for p in all_params))

    # 记录代表性参数更新前的数值。
    watched_params = {
        "GPU3_embedding": base.embed_tokens.weight,
        "GPU3_layer0_q": base.layers[0].self_attn.q_u_proj.weight,
        "GPU5_layer16_q": base.layers[16].self_attn.q_u_proj.weight,
        "GPU5_lm_head": model.lm_head.weight,
    }

    before_update = {
        name: p.detach().flatten()[:1024].clone()
        for name, p in watched_params.items()
    }

    # 无动量 SGD，不创建 Adam 一阶、二阶状态。
    optimizer = torch.optim.SGD(
        all_params,
        lr=LEARNING_RATE,
        momentum=0.0
    )

    optimizer.zero_grad(set_to_none=True)

    # 从现在开始统计训练阶段峰值显存。
    for i in range(2):
        torch.cuda.reset_peak_memory_stats(i)

    print_memory("前向传播之前")

    # =====================================================
    # Forward
    # =====================================================
    print("\n========== Forward ==========", flush=True)

    ids_gpu0 = input_ids.to(DEVICE_0)
    hidden_states = base.embed_tokens(ids_gpu0)

    position_ids = torch.arange(
        SEQ_LEN,
        dtype=torch.long,
        device=DEVICE_0
    ).unsqueeze(0)

    attention_mask = _prepare_4d_causal_attention_mask(
        None,
        (BATCH_SIZE, SEQ_LEN),
        hidden_states,
        0
    )

    for i in range(32):
        if i == 16:
            # 这个跨设备 .to() 必须保留 autograd 计算图。
            hidden_states = hidden_states.to(DEVICE_1)
            position_ids = position_ids.to(DEVICE_1)
            attention_mask = attention_mask.to(DEVICE_1)

        hidden_states = base.layers[i](
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_attentions=False
        )[0]

        if i in (0, 15, 16, 31):
            print(
                f"完成 Layer {i}, "
                f"device={hidden_states.device}, "
                f"shape={tuple(hidden_states.shape)}",
                flush=True
            )

    hidden_states = base.norm(hidden_states)
    logits = model.lm_head(hidden_states).float()

    # 标准 Causal Language Modeling Loss：
    # 用前面的 token 预测下一个 token。
    labels = input_ids.to(DEVICE_1)

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1)
    )

    print("\n真实语言模型 Loss:", loss.item(), flush=True)
    assert torch.isfinite(loss).item(), "Loss 出现 NaN 或 Inf"

    # =====================================================
    # Backward
    # =====================================================
    print("\n========== Backward ==========", flush=True)

    loss.backward()

    torch.cuda.synchronize(DEVICE_0)
    torch.cuda.synchronize(DEVICE_1)

    print("反向传播完成。", flush=True)

    # 分别检查两张 GPU 的梯度。
    print("\n========== 梯度检查 ==========", flush=True)

    gpu0_grad_ok = get_gradient_statistics(
        params_gpu0, "GPU 3"
    )
    gpu1_grad_ok = get_gradient_statistics(
        params_gpu1, "GPU 5"
    )

    # 检查关键位置的梯度，特别是跨卡边界两侧。
    key_parameters = {
        "GPU3 embedding": base.embed_tokens.weight,
        "GPU3 layer0 q_proj": base.layers[0].self_attn.q_u_proj.weight,
        "GPU5 layer16 q_proj": base.layers[16].self_attn.q_u_proj.weight,
        "GPU5 lm_head": model.lm_head.weight,
    }

    key_grad_ok = True

    for name, p in key_parameters.items():
        if p.grad is None:
            print(name, "梯度为 None", flush=True)
            key_grad_ok = False
        else:
            grad_max = p.grad.detach().abs().max().item()
            grad_norm = p.grad.detach().float().norm().item()

            print(
                f"{name}: max_grad={grad_max:.8e}, "
                f"grad_norm={grad_norm:.8e}",
                flush=True
            )

            if grad_max == 0 or not torch.isfinite(p.grad).all().item():
                key_grad_ok = False

    # 在更新前，为每个代表性参数选择梯度绝对值最大的元素。
    # 这样可以避免只检查前 1024 个元素造成浮点精度误判。
    update_probes = {}

    for name, p in watched_params.items():
        grad_flat = p.grad.detach().flatten()
        param_flat = p.detach().flatten()

        # 先选出梯度绝对值最大的 1024 个候选元素。
        k = min(1024, grad_flat.numel())
        candidate_indices = torch.topk(
            grad_flat.abs(), k=k
        ).indices

        candidate_grad = grad_flat[candidate_indices]
        candidate_param = param_flat[candidate_indices]

        # 计算 FP32 中每个候选参数的相邻浮点数间隔。
        next_values = torch.nextafter(
            candidate_param,
            torch.full_like(candidate_param, float("inf"))
        )
        ulp = (next_values - candidate_param).abs()

        # 选择理论更新量 / 浮点间隔最大的元素。
        update_ratio = (
            LEARNING_RATE * candidate_grad.abs()
        ) / ulp.clamp_min(torch.finfo(torch.float32).tiny)

        best = torch.argmax(update_ratio)
        index = candidate_indices[best].item()

        update_probes[name] = (
            index,
            param_flat[index].item(),
            grad_flat[index].item()
        )

    # =====================================================
    # Optimizer Step
    # =====================================================
    print("\n========== Optimizer Step ==========", flush=True)

    optimizer.step()

    torch.cuda.synchronize(DEVICE_0)
    torch.cuda.synchronize(DEVICE_1)

    print("SGD 参数更新完成。", flush=True)

    # 检查两张 GPU 上的代表性参数是否发生改变。
    print("\n========== 参数更新检查 ==========", flush=True)

    update_ok = True

    for name, p in watched_params.items():
        index, before_value, grad_value = update_probes[name]
        after_value = p.detach().flatten()[index].item()

        changed = after_value != before_value

        expected_value = before_value - LEARNING_RATE * grad_value

        print(
            f"{name}: "
            f"检查元素索引={index}, "
            f"更新前={before_value:.10e}, "
            f"更新后={after_value:.10e}, "
            f"理论值={expected_value:.10e}, "
            f"是否变化={changed}",
            flush=True
        )

        if not changed:
            update_ok = False

    # 峰值显存。
    torch.cuda.synchronize(DEVICE_0)
    torch.cuda.synchronize(DEVICE_1)

    print_memory("训练完成后的显存")

    # 汇总结果。
    print("\n========== 最终验证结果 ==========", flush=True)

    print("Loss finite:", bool(torch.isfinite(loss).item()))
    print("GPU 3 gradients:", "PASS" if gpu0_grad_ok else "FAIL")
    print("GPU 5 gradients:", "PASS" if gpu1_grad_ok else "FAIL")
    print("关键参数梯度:", "PASS" if key_grad_ok else "FAIL")
    print("两卡参数更新:", "PASS" if update_ok else "FAIL")

    passed = (
        torch.isfinite(loss).item()
        and gpu0_grad_ok
        and gpu1_grad_ok
        and key_grad_ok
        and update_ok
    )

    print(
        "\n双 GPU Forward + Backward + Optimizer Step:",
        "PASS" if passed else "FAIL",
        flush=True
    )

    if not passed:
        raise RuntimeError("双 GPU 训练链路验证未全部通过")

    # 不保存模型，不修改原始 checkpoint。
    print("\n本实验没有保存或覆盖任何 checkpoint。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n========== 实验发生异常 ==========", flush=True)
        traceback.print_exc()
        raise
