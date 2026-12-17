# STATUS.md — 当前项目状态

> 更新日期：2026-12-15  
> 本文件依据项目对话中已报告的脚本、日志和数值整理；服务器当前状态与 GitHub 同步状态尚未现场核验。

## 1. 当前阶段判断

**当前阶段：SVD-LLM 基线工程验证 + 真实 LLaMA 权重矩阵双卡 TSQR 前置验证。**

目前已经完成若干关键前置工作：单卡 Whitening 内存诊断、小规模双卡 TSQR 数值测试、第 0 层 Whitening 统计采集、双卡推理一致性测试，以及最小二乘求解器对照。

但以下关键事项仍未完成：
- 真实 LLaMA 权重矩阵的双卡 TSQR 分解正确性验证。
- 完整 SVD-LLM 端到端压缩及 PPL 复现。
- Swift-SVD 与 LEMS 原论文/官方代码的逐项审计和完整复现。
- 统一特征、代理误差、ILP Rank 分配及 PPO 训练。

因此，**当前不能宣称已经完成 SVD-LLM、Swift-SVD 或 LEMS 的完整论文复现，也不能宣称 PPO 已实现或优于 ILP。**

## 2. 当前实验环境（历史快照，运行前必须复核）

- 服务器项目目录：`/home/xys/code/WZL/llm/svdllm/SVD-LLM`
- Conda 环境：`svdllm`
- Python：3.9
- PyTorch：2.7.1+cu128
- Transformers：4.35.2
- GPU：历史环境记录为 6× NVIDIA RTX 5090，每卡约 32 GB
- 模型：`/home/xys/models/SVD-LLM/llama-7b-hf`
- 校准缓存：`./cache/wikitext2_256_2048_3_1.pt`
- 校准集：WikiText2，256 samples，sequence length 2048

以上是历史已知配置，不代表当前服务器实时状态。开始任何 GPU 实验前，重新检查 GPU 使用情况、进程、显存和环境版本。不得干扰其他用户进程。

## 3. 已有工作与证据

### 3.1 已通过的验证

1. **单卡 Whitening 内存诊断**
   - 32/32 层完成。
   - 峰值 allocated memory 约 10.296 GiB。
   - 日志：`memdiag_logs/llama7b_256samples_gpu0.log`。

2. **小规模双卡 TSQR 数值验证**
   - 4096×256 FP32，k=128。
   - 奇异值相对误差约 `7.8720e-06`。
   - 重构矩阵相对差异约 `4.3337e-04`。
   - 单卡 SVD 0.171 s，双卡 TSQR 0.1046 s，加速比约 1.6345×。
   - 结论仅限该小规模矩阵。

3. **LLaMA-7B 第 0 层 Whitening 统计**
   - q_proj、up_proj、down_proj 三个模块采集完成。
   - Cholesky 均成功，无 jitter。
   - 输出约 1.2 GB：`./tsqr_whitening_experiment/llama7b_layer0_whitening.pt`。
   - 统计定义仍需与原始 SVD-LLM profiling 路径逐项核对。

4. **全 32 层双卡推理一致性**
   - sequence length 128/512。
   - 单卡/双卡 logits 相对误差为 0，Greedy next-token 一致。
   - 这不是双卡 SVD 或压缩执行验证。

5. **压缩 checkpoint 双卡推理一致性**
   - 单卡/双卡 logits 误差为 0，next-token 一致。
   - 这只验证推理分布式链路，不代表完整压缩算法复现。

6. **q_proj 最小二乘求解器对照**
   - CPU solve 约 0.92 s，GPU solve 约 0.18 s。
   - 解相对差异约 `6.6615e-05`，残差约 `7.308e-04`。
   - 这是最小二乘求解器比较，不是 TSQR-SVD。

### 3.2 明确失败的验证

**双卡前向/反向与参数更新检查：**
- 前向、有限 loss、反向和梯度检查通过。
- Loss：9.5040626526。
- 参数更新检查未全部通过；`lm_head` 抽查 1024 个元素没有变化。
- 日志：`train_validate_svd_2gpu.log`。
- 最终状态：FAIL。不能表述为双卡训练成功。

### 3.3 已准备但尚未执行真实 SVD 的任务

`validate_llama7b_whitening_tsqr.py`：
- 93 行，`python -m py_compile` 已通过（用户报告）。
- 内部设置 `GPU0=3`、`GPU1=4`，并检查 `torch.cuda.device_count() > 4`。
- 该脚本是预检查，不是 SVD 实验。
- 用户尚未回传 GPU 3、4 的最新状态和预检查输出。

**重要设备索引规则：** 不要使用 `CUDA_VISIBLE_DEVICES=3,4` 启动该脚本。这样物理 GPU 3、4 会被映射成程序内的 0、1，脚本内部索引 3、4 将失效。若不修改脚本，应在所有设备可见的环境中运行，并先检查 GPU 3、4 是否空闲。

## 4. 原始 SVD-LLM 关键实现已知信息

- 原始权重先 `.float()` 转 FP32。
- Whitening/scaling 矩阵在历史代码路径中先以 FP64 求逆，再将矩阵和逆矩阵转 FP32。
- `W_scale = W @ L`，然后对 `W_scale` 做 SVD。
- 截断后通过 `VT[:k, :] @ L_inv` 反 Whitening。
- 不应擅自把“FP64 求逆后转 FP32”改为“先转 FP32 再求逆”。
- CLI `--ratio 0.2` 会转换成内部 retained ratio 0.8。
- Rank 公式：`int(m*n*retained_ratio/(m+n))`。
- 对 LLaMA-7B 第 0 层：
  - q_proj 4096×4096，k=1638；
  - up_proj 11008×4096，k=2388；
  - down_proj 4096×11008，k=2388。
- 原始 `SVDLLM.py` 是用户修改版本，必须保留，不得覆盖。

## 5. 当前优先级

### P0：完成真实矩阵 TSQR 前置检查
1. 先检查 GPU 3、4 当前利用率、显存和进程。
2. 在所有设备可见的环境运行 `validate_llama7b_whitening_tsqr.py`。
3. 检查模型路径、Whitening 文件、权重 dtype、L dtype/shape、Rank 和内存条件。
4. 将预检查结果回传并审阅；未通过不执行 SVD。

### P1：真实矩阵分解正确性
1. 先做 up_proj，使用单卡 SVD 作为参考。
2. 再做 down_proj 转置 TSQR，重点核对奇异向量交换和反 Whitening。
3. q_proj 方阵另行设计分布式 QR/SVD，不得直接套用两个 2048×4096 宽块的标准 TSQR。
4. 比较奇异值、rank-k 重构和反 Whitening 后权重，不直接比较 U/V 元素。
5. 正确性通过后再测时间和峰值显存。

### P2：守住完整 SVD-LLM 基线
- 核对完整压缩流程、checkpoint、PPL 和压缩率。
- 保证原始脚本可独立运行。
- 对照论文记录差异，不以推理一致性测试替代压缩实验。

### P3：论文与算法复现
- 审计 Swift-SVD 论文和官方实现。
- 审计 LEMS 代理误差、KL 校准、传播偏置和 ILP。
- 统一激活统计时，先核对统计定义、归一化、维度和数值稳定处理。

### P4：融合与强化学习
- 先建立统一误差模型并验证代理误差与真实 PPL/任务指标的相关性。
- 建立 ILP Rank 分配基线。
- 再构建 Gymnasium 环境和 PPO。
- 比较 ILP-only、PPO-only、ILP 专家初始化 PPO，不预设 PPO 更优。

## 6. 项目研究原则

1. 不编造论文公式、实验数据或结论。
2. 区分原论文技术与本项目新增方法。
3. 不把 SVD-LLM 和 Swift-SVD 的统计量未经核对就视为等价。
4. 避免局部误差、全局误差、传播误差重复计量。
5. 不计算完整大模型 Jacobian；优先研究低成本近似。
6. 参数量、模型文件大小、FLOPs、延迟和峰值显存分别度量。
7. 不以 Rank 总和代替真实资源成本。
8. 不预设 PPO 优于 ILP。
9. 所有新增功能独立配置、独立开关，原始 SVD-LLM 基线保持可运行。
10. RTX 5090 与论文 A100 环境差异需要如实报告。

## 7. 更新时必须补充

- 当前仓库 Commit、分支、工作区状态。
- 最新服务器 GPU 状态。
- 预检查完整日志。
- 真实矩阵 TSQR 结果和输出文件。
- 最近一次实验的命令、配置、环境与日志。
- GitHub 是否已同步相应代码和日志。


## 8. 2026-12-17：混合双卡 TSQR 原型阶段

- 已确定方案 A：模型层级并行 + 两卡大矩阵 TSQR + CPU 缓存；原始 `SVDLLM.py` 保持不动。
- 当前开发分支：`feature/hybrid-2gpu-tsqr`。
- 开发分支起点：main Commit `5246c8303b5e2c2f78ad476717b1380c988cae9c`。
- 新增 `server/SVD-LLM/hybrid_tsqr.py`：独立 TSQR-SVD 原型，支持 tall 直接分解、wide 转置分解、FP64 求逆后转 FP32、CPU 缓存和 square matrix 拒绝。
- 新增 `server/SVD-LLM/test_hybrid_tsqr.py`：小规模 CPU 代数测试。
- 新增 `server/SVD-LLM/HYBRID_2GPU_README.md`：接口和实验门槛说明。
- 当前最新开发分支 Commit：`c16ab1f6e27cb6b5bdcdfa2227f6e06a8b18b22b`（文档提交；需以分支实时 HEAD 为准）。
- **验证状态：代码已写入 GitHub 分支，但本轮尚未在服务器 RTX 5090 上运行；CPU 单元测试也尚未执行。** 本对话执行环境无 CUDA，不能据此声称 GPU 验证通过。
- 尚未接入模型加载、Whitening 统计、模块权重替换、完整 PPL 或 Sequential LoRA。
- 下一步唯一优先任务：在服务器运行 CPU algebra tests，再做第 0 层 up_proj 的真实双卡 TSQR 与单卡参考 SVD 对照；未通过前不处理 down_proj 和全模型。
