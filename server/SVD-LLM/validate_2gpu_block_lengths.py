import os
import gc
import time
import torch
import torch.nn.functional as F

from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    apply_rotary_pos_emb,
)

MODEL_DIR = "/home/xys/models/SVD-LLM/llama-7b-hf"
SHARD = os.path.join(MODEL_DIR, "pytorch_model-00001-of-00033.bin")
PREFIX = "model.layers.0."

BATCH_SIZE = 1
SEQ_LENGTHS = [128, 512, 1024]
SEED = 42

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

device0 = torch.device("cuda:0")
device1 = torch.device("cuda:1")

print("=" * 76)
print("LLaMA Transformer Block: Sequence Length Validation")
print("=" * 76)
print("GPU 0:", torch.cuda.get_device_name(0))
print("GPU 1:", torch.cuda.get_device_name(1))
print("Sequence lengths:", SEQ_LENGTHS)

# ------------------------------------------------------------
# 1. 加载真实第 0 层权重
# ------------------------------------------------------------
print("\n[1/4] Loading layer-0 weights...")

state = torch.load(
    SHARD,
    map_location="cpu",
    weights_only=True,
)

layer_state = {
    name[len(PREFIX):]: tensor.float().contiguous()
    for name, tensor in state.items()
    if name.startswith(PREFIX)
}

del state
gc.collect()

print("Loaded layer tensors:", len(layer_state))

# ------------------------------------------------------------
# 2. 创建单 GPU 参考 Block
# ------------------------------------------------------------
print("\n[2/4] Building reference Transformer Block...")

config = LlamaConfig.from_pretrained(MODEL_DIR)
config.pretraining_tp = 1
config.use_cache = False

hidden_size = config.hidden_size
num_heads = config.num_attention_heads
num_kv_heads = getattr(
    config, "num_key_value_heads", num_heads
)
intermediate_size = config.intermediate_size
head_dim = hidden_size // num_heads

assert hidden_size == 4096
assert num_heads == 32
assert num_kv_heads == 32
assert num_heads % 2 == 0
assert intermediate_size % 2 == 0
assert max(SEQ_LENGTHS) <= config.max_position_embeddings

layer = LlamaDecoderLayer(config)
load_result = layer.load_state_dict(layer_state, strict=False)

print("Missing keys:", load_result.missing_keys)
print("Unexpected keys:", load_result.unexpected_keys)

layer = layer.to(device=device0, dtype=torch.float32).eval()

# 检查 checkpoint 中的 RoPE inv_freq 与模型配置生成值是否一致
saved_inv_freq = layer_state["self_attn.rotary_emb.inv_freq"]
model_inv_freq = layer.self_attn.rotary_emb.inv_freq.detach().cpu()

print(
    "RoPE inv_freq max difference:",
    (saved_inv_freq - model_inv_freq).abs().max().item()
)

# 双 GPU 所需的第二半权重提前放到 GPU 1，避免每轮重复传输
attn = layer.self_attn
mlp = layer.mlp

half_hidden = hidden_size // 2
half_heads = num_heads // 2
half_intermediate = intermediate_size // 2

dual_weights = {
    "q": attn.q_proj.weight[half_hidden:].detach().to(device1),
    "k": attn.k_proj.weight[half_hidden:].detach().to(device1),
    "v": attn.v_proj.weight[half_hidden:].detach().to(device1),
    "o": attn.o_proj.weight[:, half_hidden:].detach().to(device1),
    "gate": mlp.gate_proj.weight[half_intermediate:].detach().to(device1),
    "up": mlp.up_proj.weight[half_intermediate:].detach().to(device1),
    "down": mlp.down_proj.weight[:, half_intermediate:].detach().to(device1),
}

# ------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------
def rms_norm(x, norm_module):
    input_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + norm_module.variance_epsilon)
    return norm_module.weight * x.to(input_dtype)


def cpu_sum_to_gpu(a, b):
    # GPU 间不依赖 P2P，通过 CPU 汇总
    return (a.cpu() + b.cpu()).to(device0)


def compare(name, reference, candidate):
    diff = reference - candidate

    max_abs = diff.abs().max().item()
    mean_abs = diff.abs().mean().item()

    denominator = torch.linalg.vector_norm(reference).item()
    numerator = torch.linalg.vector_norm(diff).item()
    relative = numerator / max(denominator, 1e-30)

    print(f"\n{name}")
    print(f"  Max absolute error : {max_abs:.10e}")
    print(f"  Mean absolute error: {mean_abs:.10e}")
    print(f"  Relative error     : {relative:.10e}")

    return relative


def dual_forward(hidden_cpu, mask, position_ids):
    hidden0 = hidden_cpu.to(device0)
    hidden1 = hidden_cpu.to(device1)

    # Attention 前置 RMSNorm
    normed = rms_norm(hidden0, layer.input_layernorm)
    normed0 = normed
    normed1 = normed.to(device1)

    # Q/K/V 投影
    q0 = F.linear(normed0, attn.q_proj.weight[:half_hidden])
    q1 = F.linear(normed1, dual_weights["q"])

    k0 = F.linear(normed0, attn.k_proj.weight[:half_hidden])
    k1 = F.linear(normed1, dual_weights["k"])

    v0 = F.linear(normed0, attn.v_proj.weight[:half_hidden])
    v1 = F.linear(normed1, dual_weights["v"])

    def reshape_heads(x):
        return x.view(
            BATCH_SIZE,
            x.shape[1],
            half_heads,
            head_dim,
        ).transpose(1, 2)

    q0, k0, v0 = map(reshape_heads, (q0, k0, v0))
    q1, k1, v1 = map(reshape_heads, (q1, k1, v1))

    seq_len = hidden_cpu.shape[1]

    # RoPE
    cos, sin = attn.rotary_emb(v0, seq_len=seq_len)

    q0, k0 = apply_rotary_pos_emb(
        q0, k0, cos, sin, position_ids
    )

    q1, k1 = apply_rotary_pos_emb(
        q1,
        k1,
        cos.to(device1),
        sin.to(device1),
        position_ids.to(device1),
    )

    mask0 = mask
    mask1 = mask.to(device1)

    # 每张 GPU 独立计算一半注意力头
    def attention_heads(q, k, v, attention_mask):
        scores = torch.matmul(
            q, k.transpose(2, 3)
        ) / (head_dim ** 0.5)

        scores = scores + attention_mask

        probabilities = F.softmax(
            scores,
            dim=-1,
            dtype=torch.float32,
        ).to(q.dtype)

        output = torch.matmul(probabilities, v)

        return output.transpose(1, 2).contiguous().view(
            BATCH_SIZE,
            seq_len,
            half_hidden,
        )

    head_output0 = attention_heads(q0, k0, v0, mask0)
    head_output1 = attention_heads(q1, k1, v1, mask1)

    # O 投影：部分输出相加
    o0 = F.linear(
        head_output0,
        attn.o_proj.weight[:, :half_hidden],
    )
    o1 = F.linear(
        head_output1,
        dual_weights["o"],
    )

    attention_output = cpu_sum_to_gpu(o0, o1)

    # 第一次残差连接
    hidden_after_attention = hidden0 + attention_output

    # MLP 前置 RMSNorm
    mlp_input = rms_norm(
        hidden_after_attention,
        layer.post_attention_layernorm,
    )

    mlp_input0 = mlp_input
    mlp_input1 = mlp_input.to(device1)

    # Gate / Up 投影
    gate0 = F.linear(
        mlp_input0,
        mlp.gate_proj.weight[:half_intermediate],
    )
    gate1 = F.linear(
        mlp_input1,
        dual_weights["gate"],
    )

    up0 = F.linear(
        mlp_input0,
        mlp.up_proj.weight[:half_intermediate],
    )
    up1 = F.linear(
        mlp_input1,
        dual_weights["up"],
    )

    intermediate0 = F.silu(gate0) * up0
    intermediate1 = F.silu(gate1) * up1

    # Down 投影：部分输出相加
    down0 = F.linear(
        intermediate0,
        mlp.down_proj.weight[:, :half_intermediate],
    )
    down1 = F.linear(
        intermediate1,
        dual_weights["down"],
    )

    mlp_output = cpu_sum_to_gpu(down0, down1)

    # 第二次残差连接
    final_output = hidden_after_attention + mlp_output

    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    return (
        attention_output.detach().cpu(),
        mlp_output.detach().cpu(),
        final_output.detach().cpu(),
    )


# ------------------------------------------------------------
# 3. 依次测试三种序列长度
# ------------------------------------------------------------
results = []

for seq_len in SEQ_LENGTHS:
    print("\n" + "=" * 76)
    print(f"Testing sequence length = {seq_len}")
    print("=" * 76)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED + seq_len)

    hidden_cpu = torch.randn(
        BATCH_SIZE,
        seq_len,
        hidden_size,
        generator=generator,
        dtype=torch.float32,
    )

    position_ids = torch.arange(
        seq_len,
        dtype=torch.long,
    ).unsqueeze(0).to(device0)

    # 因果 Attention Mask
    mask = torch.full(
        (BATCH_SIZE, 1, seq_len, seq_len),
        torch.finfo(torch.float32).min,
        dtype=torch.float32,
        device=device0,
    )
    mask = torch.triu(mask, diagonal=1)

    captured = {}

    def capture_attention(module, inputs, output):
        captured["attention"] = output[0].detach().cpu()

    def capture_mlp(module, inputs, output):
        captured["mlp"] = output.detach().cpu()

    hook1 = layer.self_attn.register_forward_hook(capture_attention)
    hook2 = layer.mlp.register_forward_hook(capture_mlp)

    # 单 GPU 参考计算
    with torch.inference_mode():
        hidden_single = hidden_cpu.to(device0)

        torch.cuda.synchronize(0)
        start = time.perf_counter()

        single_output = layer(
            hidden_states=hidden_single,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
            output_attentions=False,
        )[0]

        torch.cuda.synchronize(0)
        single_time = time.perf_counter() - start

    hook1.remove()
    hook2.remove()

    single_attention = captured["attention"]
    single_mlp = captured["mlp"]
    single_output = single_output.detach().cpu()

    del hidden_single
    torch.cuda.empty_cache()

    # 双 GPU 张量并行计算
    with torch.inference_mode():
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        start = time.perf_counter()

        dual_attention, dual_mlp, dual_output = dual_forward(
            hidden_cpu,
            mask,
            position_ids,
        )

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)

        dual_time = time.perf_counter() - start

    print(f"Input shape: {tuple(hidden_cpu.shape)}")
    print(f"Single GPU time: {single_time * 1000:.3f} ms")
    print(f"Dual GPU time  : {dual_time * 1000:.3f} ms")

    attn_err = compare(
        "Attention output",
        single_attention,
        dual_attention,
    )

    mlp_err = compare(
        "MLP output",
        single_mlp,
        dual_mlp,
    )

    final_err = compare(
        "Final Block output",
        single_output,
        dual_output,
    )

    passed = (
        attn_err < 1e-5
        and mlp_err < 1e-5
        and final_err < 1e-5
    )

    print("\nCase result:", "PASS" if passed else "CHECK")

    results.append({
        "seq_len": seq_len,
        "attention": attn_err,
        "mlp": mlp_err,
        "final": final_err,
        "passed": passed,
        "single_ms": single_time * 1000,
        "dual_ms": dual_time * 1000,
    })

    # 每轮结束释放临时数据
    del hidden_cpu, mask, position_ids
    del single_attention, single_mlp, single_output
    del dual_attention, dual_mlp, dual_output
    captured.clear()

    gc.collect()
    torch.cuda.empty_cache()

# ------------------------------------------------------------
# 4. 汇总结果
# ------------------------------------------------------------
print("\n" + "=" * 76)
print("FINAL SUMMARY")
print("=" * 76)

print(
    f"{'Seq Len':>10} "
    f"{'Attention Error':>18} "
    f"{'MLP Error':>18} "
    f"{'Final Error':>18} "
    f"{'Result':>10}"
)

for r in results:
    print(
        f"{r['seq_len']:>10} "
        f"{r['attention']:>18.6e} "
        f"{r['mlp']:>18.6e} "
        f"{r['final']:>18.6e} "
        f"{('PASS' if r['passed'] else 'CHECK'):>10}"
    )

print("\nTiming (reference only)")
for r in results:
    print(
        f"Seq {r['seq_len']:4d}: "
        f"single={r['single_ms']:.3f} ms, "
        f"dual={r['dual_ms']:.3f} ms"
    )

all_passed = all(r["passed"] for r in results)

print("\nAll sequence lengths passed:", all_passed)
print("=" * 76)

del dual_weights, layer, layer_state
gc.collect()
torch.cuda.empty_cache()
