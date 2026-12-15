import os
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
SEQ_LEN = 16
SEED = 42

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2

device0 = torch.device("cuda:0")
device1 = torch.device("cuda:1")

print("=" * 72)
print("Full LLaMA Transformer Block: Single GPU vs Dual GPU")
print("=" * 72)
print("GPU 0:", torch.cuda.get_device_name(0))
print("GPU 1:", torch.cuda.get_device_name(1))

# ------------------------------------------------------------
# 1. 读取第 0 层真实权重
# ------------------------------------------------------------
print("\n[1/6] Loading layer-0 checkpoint shard...")

state = torch.load(
    SHARD,
    map_location="cpu",
    weights_only=True,
)

layer_state = {}
for name, tensor in state.items():
    if name.startswith(PREFIX):
        short_name = name[len(PREFIX):]
        layer_state[short_name] = tensor.float().contiguous()

del state

print("Loaded tensors:", len(layer_state))
for name, tensor in layer_state.items():
    print(f"  {name:45s} {tuple(tensor.shape)}")

# ------------------------------------------------------------
# 2. 创建 Transformers 原生 LLaMA Decoder Layer
# ------------------------------------------------------------
print("\n[2/6] Building reference Transformer Block...")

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
assert num_kv_heads == 32, (
    "This script currently expects 32 KV heads."
)
assert num_heads % 2 == 0
assert intermediate_size % 2 == 0

layer = LlamaDecoderLayer(config)
load_result = layer.load_state_dict(layer_state, strict=False)

print("Missing keys:", load_result.missing_keys)
print("Unexpected keys:", load_result.unexpected_keys)

layer = layer.to(device=device0, dtype=torch.float32).eval()

# ------------------------------------------------------------
# 3. 准备相同输入和因果 Attention Mask
# ------------------------------------------------------------
print("\n[3/6] Preparing deterministic input...")

generator = torch.Generator(device="cpu")
generator.manual_seed(SEED)

hidden_cpu = torch.randn(
    BATCH_SIZE,
    SEQ_LEN,
    hidden_size,
    generator=generator,
    dtype=torch.float32,
)

hidden_single = hidden_cpu.to(device0)
hidden_dual = hidden_cpu.to(device0)

position_ids = torch.arange(
    SEQ_LEN, dtype=torch.long
).unsqueeze(0).to(device0)

# Causal mask: 当前位置只能看到自己和之前的位置
mask = torch.full(
    (BATCH_SIZE, 1, SEQ_LEN, SEQ_LEN),
    torch.finfo(torch.float32).min,
    dtype=torch.float32,
    device=device0,
)
mask = torch.triu(mask, diagonal=1)

print("Input shape:", tuple(hidden_cpu.shape))
print("Attention mask shape:", tuple(mask.shape))

# ------------------------------------------------------------
# 4. 单 GPU：执行 Transformers 原生完整 Block
# ------------------------------------------------------------
print("\n[4/6] Running reference block on GPU 0...")

captured = {}

def capture_attention(module, inputs, output):
    captured["attention"] = output[0].detach().cpu()

def capture_mlp(module, inputs, output):
    captured["mlp"] = output.detach().cpu()

hook1 = layer.self_attn.register_forward_hook(capture_attention)
hook2 = layer.mlp.register_forward_hook(capture_mlp)

with torch.inference_mode():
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

single_output_cpu = single_output.detach().cpu()
single_attention_cpu = captured["attention"]
single_mlp_cpu = captured["mlp"]

hook1.remove()
hook2.remove()

print("Single output shape:", tuple(single_output_cpu.shape))
print(f"Single block time: {single_time * 1000:.3f} ms")

# ------------------------------------------------------------
# 5. 双 GPU：按 Attention Head 和 MLP 中间维度切分
# ------------------------------------------------------------
print("\n[5/6] Running tensor-parallel block on GPUs 0 and 1...")

attn = layer.self_attn
mlp = layer.mlp

half_heads = num_heads // 2
half_hidden = hidden_size // 2
half_intermediate = intermediate_size // 2

def rms_norm(x, norm_module):
    # 与 Transformers LlamaRMSNorm 的 FP32 计算方式一致
    input_dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + norm_module.variance_epsilon)
    return norm_module.weight * x.to(input_dtype)

def cpu_sum_to_gpu(a, b):
    # 明确通过 CPU 中转，避免依赖 GPU P2P
    return (a.cpu() + b.cpu()).to(device0)

with torch.inference_mode():
    # ---------- Attention 前置 RMSNorm ----------
    normed = rms_norm(
        hidden_dual,
        layer.input_layernorm,
    )

    normed0 = normed.to(device0)
    normed1 = normed.to(device1)

    # ---------- Q/K/V 投影：每张 GPU 负责一半注意力头 ----------
    q0 = F.linear(
        normed0,
        attn.q_proj.weight[:half_hidden],
    )
    q1 = F.linear(
        normed1,
        attn.q_proj.weight[half_hidden:].to(device1),
    )

    k0 = F.linear(
        normed0,
        attn.k_proj.weight[:half_hidden],
    )
    k1 = F.linear(
        normed1,
        attn.k_proj.weight[half_hidden:].to(device1),
    )

    v0 = F.linear(
        normed0,
        attn.v_proj.weight[:half_hidden],
    )
    v1 = F.linear(
        normed1,
        attn.v_proj.weight[half_hidden:].to(device1),
    )

    def reshape_heads(x):
        return x.view(
            BATCH_SIZE,
            SEQ_LEN,
            half_heads,
            head_dim,
        ).transpose(1, 2)

    q0, k0, v0 = map(reshape_heads, (q0, k0, v0))
    q1, k1, v1 = map(reshape_heads, (q1, k1, v1))

    # ---------- RoPE：使用同一组 cos/sin ----------
    cos, sin = attn.rotary_emb(v0, seq_len=SEQ_LEN)

    cos1 = cos.to(device1)
    sin1 = sin.to(device1)

    position_ids1 = position_ids.to(device1)

    q0, k0 = apply_rotary_pos_emb(
        q0, k0, cos, sin, position_ids
    )
    q1, k1 = apply_rotary_pos_emb(
        q1, k1, cos1, sin1, position_ids1
    )

    # ---------- 每张 GPU 独立计算自己负责的注意力头 ----------
    mask0 = mask
    mask1 = mask.to(device1)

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
            SEQ_LEN,
            half_hidden,
        )

    head_output0 = attention_heads(q0, k0, v0, mask0)
    head_output1 = attention_heads(q1, k1, v1, mask1)

    # ---------- O 投影：两张卡分别计算部分输出，再相加 ----------
    o0 = F.linear(
        head_output0,
        attn.o_proj.weight[:, :half_hidden],
    )
    o1 = F.linear(
        head_output1,
        attn.o_proj.weight[:, half_hidden:].to(device1),
    )

    attention_output = cpu_sum_to_gpu(o0, o1)

    # 第一次残差连接
    hidden_after_attention = hidden_dual + attention_output

    # ---------- MLP 前置 RMSNorm ----------
    mlp_input = rms_norm(
        hidden_after_attention,
        layer.post_attention_layernorm,
    )

    mlp_input0 = mlp_input.to(device0)
    mlp_input1 = mlp_input.to(device1)

    # ---------- Gate / Up：切分中间维度 ----------
    gate0 = F.linear(
        mlp_input0,
        mlp.gate_proj.weight[:half_intermediate],
    )
    gate1 = F.linear(
        mlp_input1,
        mlp.gate_proj.weight[half_intermediate:].to(device1),
    )

    up0 = F.linear(
        mlp_input0,
        mlp.up_proj.weight[:half_intermediate],
    )
    up1 = F.linear(
        mlp_input1,
        mlp.up_proj.weight[half_intermediate:].to(device1),
    )

    intermediate0 = F.silu(gate0) * up0
    intermediate1 = F.silu(gate1) * up1

    # ---------- Down：两张卡计算部分输出，再相加 ----------
    down0 = F.linear(
        intermediate0,
        mlp.down_proj.weight[:, :half_intermediate],
    )
    down1 = F.linear(
        intermediate1,
        mlp.down_proj.weight[:, half_intermediate:].to(device1),
    )

    mlp_output = cpu_sum_to_gpu(down0, down1)

    # 第二次残差连接
    dual_output = hidden_after_attention + mlp_output

    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

dual_output_cpu = dual_output.detach().cpu()
dual_attention_cpu = attention_output.detach().cpu()
dual_mlp_cpu = mlp_output.detach().cpu()

# ------------------------------------------------------------
# 6. 比较关键中间结果和最终结果
# ------------------------------------------------------------
print("\n[6/6] Comparing single-GPU and dual-GPU results...")

def compare(name, reference, candidate):
    diff = reference - candidate

    max_abs = diff.abs().max().item()
    mean_abs = diff.abs().mean().item()

    denominator = torch.linalg.vector_norm(reference).item()
    numerator = torch.linalg.vector_norm(diff).item()

    relative = numerator / max(denominator, 1e-30)

    print(f"\n{name}")
    print(f"  Reference shape : {tuple(reference.shape)}")
    print(f"  Candidate shape : {tuple(candidate.shape)}")
    print(f"  Max abs error   : {max_abs:.10e}")
    print(f"  Mean abs error  : {mean_abs:.10e}")
    print(f"  Relative error  : {relative:.10e}")

    return relative

attn_error = compare(
    "Attention output",
    single_attention_cpu,
    dual_attention_cpu,
)

mlp_error = compare(
    "MLP output",
    single_mlp_cpu,
    dual_mlp_cpu,
)

final_error = compare(
    "Final Transformer Block output",
    single_output_cpu,
    dual_output_cpu,
)

print("\n" + "=" * 72)
print("FINAL SUMMARY")
print("=" * 72)
print(f"Single GPU block time : {single_time * 1000:.3f} ms")
print(f"Attention relative err: {attn_error:.10e}")
print(f"MLP relative err      : {mlp_error:.10e}")
print(f"Final relative err    : {final_error:.10e}")

print("\nOutput shapes equal:",
      single_output_cpu.shape == dual_output_cpu.shape)

print("Numerical check (relative error < 1e-5):",
      final_error < 1e-5)

print("=" * 72)

del layer, layer_state
torch.cuda.empty_cache()
