# SESSION_HANDOFF.md — 下一窗口交接

> 更新日期：2026-12-15  
> 目标：让下一次会话从可验证的真实进度继续，不重复猜测，也不误报实验状态。

## 1. 项目目标

在 SVD-LLM 工程基础上，研究融合 Swift-SVD 激活感知特征、LEMS 代理误差/全局 ILP Rank 分配和 PPO 的自适应低秩模型压缩框架。

研究顺序必须是：
1. 先保证 SVD-LLM 原始基线与压缩执行器可信。
2. 再审计 Swift-SVD 和 LEMS 原论文及官方代码。
3. 建立统一激活统计和误差预测。
4. 建立 ILP 全局 Rank 分配基线。
5. 再研究 PPO 与 ILP+PPO。
6. 最后开展多目标 Pareto 实验和消融。

## 2. 当前真实进度摘要

### 已有证据支持的工作
- 单卡 Whitening 内存诊断：32/32 层完成，峰值 allocated 约 10.296 GiB。
- 小规模双卡 TSQR：数值验证通过；4096×256 FP32，奇异值相对误差约 7.87e-06，重构差异约 4.33e-04，加速比约 1.63×。
- LLaMA-7B 第 0 层 q_proj/up_proj/down_proj Whitening 统计采集完成，Cholesky 均成功，无 jitter。
- 全 32 层模型双卡推理一致性通过：所测 seq_len 128/512 logits 相对误差为 0，Greedy token 一致。
- 压缩 checkpoint 双卡推理一致性通过：所测 logits 误差为 0，next-token 一致。
- q_proj 最小二乘求解器对照完成：GPU solve 约 0.18 s，CPU solve 约 0.92 s，解相对差异约 6.66e-05，残差约 7.308e-04。
- 原始 SVD-LLM Whitening 关键数据类型顺序和 Rank 计算路径已审阅。

### 明确失败
- `train_validate_svd_2gpu.py`：前向、loss、反向和梯度检查通过，但参数更新检查未全部通过；`lm_head` 抽查 1024 个元素无变化；最终 FAIL。不得描述为训练成功。

### 当前最近任务
- `validate_llama7b_whitening_tsqr.py` 已创建并通过语法检查。
- 该脚本只做预检查，真实矩阵 SVD 尚未执行。
- 用户尚未回传 GPU 3、4 最新状态和预检查结果。

## 3. 下一次会话第一步：只做预检查

服务器历史工作目录：
`/home/xys/code/WZL/llm/svdllm/SVD-LLM`

Conda 环境：
`svdllm`

在服务器运行前，先确认当前路径和 GPU 3、4 状态。建议本轮只给用户这一组命令，不要同时安排后续 SVD：

```bash
cd /home/xys/code/WZL/llm/svdllm/SVD-LLM
conda activate svdllm

echo "===== GPU 3/4 status ====="
nvidia-smi -i 3,4

echo "===== Preflight only; no SVD ====="
python validate_llama7b_whitening_tsqr.py
```

**不要设置 `CUDA_VISIBLE_DEVICES=3,4`。** 脚本内部使用 `GPU0=3`、`GPU1=4`，并检查可见设备数大于 4。设置该环境变量会将两张物理卡重映射为程序内的 0、1，导致脚本断言失败。

执行后让用户完整回传：
- `nvidia-smi -i 3,4` 输出；
- 预检查脚本完整输出；
- 若失败，提供完整 traceback。

审阅结果后再决定下一步。不要在预检查未通过时执行任何 SVD。

## 4. 预检查通过后的实验顺序

1. **up_proj 真实矩阵 TSQR**
   - 矩阵形状 11008×4096。
   - 可按行拆成两个 5504×4096 tall-skinny 分块。
   - 与单卡 SVD 对照奇异值、rank-k 重构、反 Whitening 后权重。
2. **down_proj 真实矩阵 TSQR**
   - 原矩阵 4096×11008。
   - 可考虑转置为 11008×4096 后执行。
   - 必须推导并核对左右奇异向量交换与反 Whitening 方向。
3. **q_proj 方阵**
   - 4096×4096。
   - 不能直接将其拆为两个 2048×4096 宽块并套用标准 tall-skinny TSQR。
   - 先单卡参考，另行设计分布式 QR/SVD。
4. 每次只处理一个矩阵，及时释放显存；先验证正确性，再测试性能。
5. 所有输出写入独立目录，不覆盖原始权重、checkpoint 或 Whitening 文件。

## 5. 已知环境（运行前复核）

- Python 3.9
- PyTorch 2.7.1+cu128
- Transformers 4.35.2
- 历史记录：6×NVIDIA RTX 5090，每卡约 32 GB
- 模型：`/home/xys/models/SVD-LLM/llama-7b-hf`
- 校准缓存：`./cache/wikitext2_256_2048_3_1.pt`
- WikiText2：256 samples，sequence length 2048

这些均为历史快照。不得假设当前设备空闲；不得杀掉其他用户进程。

## 6. 代码保护规则

- 原始 `SVDLLM.py` 是用户修改版，不得覆盖。
- `SVDLLM_memdiag.py` 和历史诊断脚本保留。
- 不覆盖已有 checkpoint、统计缓存、日志和输出文件。
- 新增实验用新脚本、新日志、新目录。
- 修改代码前先检查 Git 状态并备份/使用独立分支。
- 一次只给一组命令；解释每条命令用途，等用户执行回传后再继续。
- 不擅自启动长时间或高显存任务。

## 7. 重要算法实现提示

- 原始 SVD-LLM 路径：FP32 权重；scaling 矩阵 FP64 求逆后再分别转 FP32；`W_scale = W @ L`；SVD；截断后 `VT[:k] @ L_inv` 反 Whitening。
- 不要改变 FP64 求逆与 FP32 转换顺序。
- CLI `--ratio 0.2` 转成内部 retained ratio 0.8。
- Rank 公式：`int(m*n*retained_ratio/(m+n))`。
- 第 0 层 q_proj Rank=1638；up_proj/down_proj Rank=2388（retained ratio 0.8）。
- 比较 TSQR 与单卡 SVD 时不要直接逐元素比较 U/V；应比较奇异值、rank-k 重构及反 Whitening 后矩阵。

## 8. 后续科研任务（暂不提前实现 PPO）

- 逐项审计 Swift-SVD 激活统计、协方差、Effective Rank 与局部误差。
- 逐项审计 LEMS 代理误差、KL 校准、传播偏置、ILP 约束和 Rank 分配。
- 建立 SVD-LLM 与 Swift-SVD 统计定义对照表，避免重复采集和错误共享。
- 建立统一误差模型并检验与真实 PPL/任务指标的相关性。
- 先做 ILP allocator，再做 PPO；保留 ILP-only、PPO-only、ILP+PPO 对照。
- 不预设 PPO 优于 ILP。

## 9. 下一次会话结束时必须更新

- `EXPERIMENTS.md`：新增实验编号、结果、日志和结论。
- `STATUS.md`：更新当前阶段及 P0/P1 状态。
- `ISSUES.md`：关闭或新增问题时附证据。
- `SESSION_HANDOFF.md`：更新下一步唯一明确任务。
- 同步代码、配置、日志和记忆文件到 GitHub；若连接没有写入权限，则明确告知用户手动上传，不得声称已提交。


## 10. 2026-12-17 最新交接：Hybrid TSQR 原型

- 当前分支：`feature/hybrid-2gpu-tsqr`，基于 main `5246c8303b5e2c2f78ad476717b1380c988cae9c`。
- 已新增 `server/SVD-LLM/hybrid_tsqr.py`、`test_hybrid_tsqr.py`、`HYBRID_2GPU_README.md`；原始 `SVDLLM.py` 未改。
- 该原型实现双路 TSQR、CPU Q/R 缓存、FP64 inverse 后转 FP32、wide transpose 方向变换，并拒绝 square q_proj。
- **不要声称已验证**：本轮没有运行 CPU tests，也没有 RTX 5090 CUDA 测试。
- 下一步只做一件事：服务器端先运行 CPU tests；通过后进行第 0 层 up_proj 真实矩阵双卡/单卡 SVD 对照。不要直接跑 down_proj、q_proj 或全模型。
- 服务器建议命令：
  ```bash
  cd /home/xys/code/WZL/llm/svdllm/SVD-LLM
  conda activate svdllm
  python -m unittest -v test_hybrid_tsqr.py
  ```
- CPU 测试通过后，先确认两张目标 RTX 5090 空闲及可用显存，再准备 up_proj 真实权重测试。不得设置错误的 CUDA_VISIBLE_DEVICES 映射；设备编号以本次 `nvidia-smi` 与脚本配置一致为准。
