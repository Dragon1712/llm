# EXPERIMENTS.md — 实验计划与结果台账

> 更新日期：2026-12-15  
> 信息来源：截至本次更新的项目对话记录与已报告日志/脚本信息。服务器当前状态、文件是否已同步 GitHub、日志是否完整仍需在服务器端复核。

## 1. 实验记录原则

- 只有存在运行日志、配置、输出文件或可复现记录时，才能标记为“完成”。
- “讨论过方法”不等于“复现成功”；“脚本通过语法检查”不等于“实验运行成功”。
- 区分算法正确性、工程并行正确性、性能收益和论文复现完整性。
- 不覆盖原始 `SVDLLM.py`、已有 checkpoint、统计缓存和历史日志；新增实验使用独立脚本与输出目录。
- 每次实验记录 Commit、命令、配置、数据版本、随机种子、硬件、软件环境和日志路径。
- 未经核实的结果标记为“待复核”，不推断为已上传 GitHub。

## 2. 当前实验总览

| ID | 实验/方法 | 当前状态 | 说明 |
|---|---|---|---|
| E1 | 原始模型参考评估 | 待核实 | 尚未在本台账中形成可核验的 PPL/Accuracy 记录 |
| E2 | SVD-LLM 原始压缩基线 | 部分验证/待完整复现 | Whitening 统计和部分压缩后推理链路已验证；完整端到端基线结果未核实 |
| E3 | Swift-SVD | 待复现/审计 | 需要核对官方论文、代码、统计定义与实验配置 |
| E4 | LEMS | 待复现/审计 | 需要核对代理误差、KL 校准、传播偏置、ILP 与论文实验表 |
| E5 | SVD-LLM + Swift-SVD | 未开始 | 统一激活统计定义后再实现 |
| E6 | SVD-LLM + LEMS | 未开始 | 先完成 LEMS 误差模型与 ILP 审计 |
| E7 | 三者融合，不使用 RL | 未开始 | 建立统一特征、误差模型与传统分配基线 |
| E8 | 三者融合 + PPO | 未开始 | PPO 不能早于可信代理误差与 Rank 环境 |
| E9 | 三者融合 + ILP | 未开始 | 作为 PPO 的全局优化对照 |
| E10 | 三者融合 + ILP 专家初始化 PPO | 未开始 | 需与 PPO-only、ILP-only 公平比较 |

## 3. 已有实验记录

### EXP-20261213-01：单卡 Whitening 内存诊断

- 状态：成功（诊断任务）
- 脚本：`SVDLLM_memdiag.py`
- 日志：`memdiag_logs/llama7b_256samples_gpu0.log`
- 模型：LLaMA-7B
- 校准数据：WikiText2，256 samples，sequence length 2048
- 结果：32/32 层完成；峰值 allocated memory 约 10.296 GiB。
- 结论：单卡 Whitening 统计流程在该配置下完成，得到一次内存诊断基准。
- 限制：这不是完整模型压缩实验；当前上下文未确认该日志是否已同步 GitHub。

### EXP-20261213-02：小规模双卡 TSQR 数值验证

- 状态：成功（小规模数值验证）
- 脚本：`validate_tsqr_2gpu.py`
- 输入矩阵：4096×256，FP32；目标截断秩 k=128。
- 单卡 SVD 时间：0.171 s。
- 双卡 TSQR 时间：0.1046 s。
- 单卡峰值显存：GPU0 约 0.022 GiB。
- 双卡峰值显存：GPU0 约 0.019 GiB，GPU1 约 0.017 GiB。
- 奇异值相对误差：`7.872035894251894e-06`。
- 重构矩阵相对差异：`0.0004333749529905617`。
- 单卡近似误差：`0.6275960803031921`。
- 双卡近似误差：`0.6275966763496399`。
- 加速比：约 1.6345×。
- 结论：小规模 TSQR 实现初步通过数值一致性验证，并在该测试矩阵上观察到速度收益。
- 限制：不能据此推断真实 LLaMA 权重矩阵上的 TSQR 已正确，也不能外推真实压缩速度收益。

### EXP-20261214-01：LLaMA-7B 第 0 层 Whitening 统计

- 状态：成功（统计采集与保存）
- 脚本：`validate_llama7b_layer0_whitening.py`
- 模型路径：`/home/xys/models/SVD-LLM/llama-7b-hf`
- 校准缓存：`./cache/wikitext2_256_2048_3_1.pt`
- 数据：WikiText2，256 samples，sequence length 2048。
- 采集模块：
  - `self_attn.q_proj`
  - `mlp.up_proj`
  - `mlp.down_proj`
- 方法：捕获第 0 层输入，独立执行第 0 层 forward，并对三个 Linear 模块注册 hook 收集真实输入激活；Gram 矩阵以 FP32 累积，随后转 FP64 做 Cholesky。
- Cholesky：三个模块均成功，未使用 jitter。
- 输出：`./tsqr_whitening_experiment/llama7b_layer0_whitening.pt`，约 1.2 GB，CPU 保存。
- 权重形状/dtype：
  - q_proj：4096×4096，FP16
  - up_proj：11008×4096，FP16
  - down_proj：4096×11008，FP16
- 结论：第 0 层三个目标模块的激活统计已采集并保存。
- 待核实：`XᵀX` 的累积、样本归一化、token 维度处理等细节，仍需与原始 SVD-LLM profiling 代码逐项比对；不能仅因都称为二阶统计就认定完全等价。
- 限制：这不是 TSQR 分解，也不是全模型压缩。

### EXP-20261214-02：SVD-LLM Whitening 实现与 Rank 计算审阅

- 状态：代码路径审阅完成（非新运行实验）
- 原始实现关键路径：
  1. `W = weight.data.float().to(dev)`，权重转 FP32。
  2. 从 `profiling_mat[i][name]` 读取 scaling/Cholesky 矩阵。
  3. 先对该矩阵求逆；若失败则加 `1e-6 I` 后重试。
  4. scaling 矩阵与逆矩阵再转 FP32。
  5. `W_scale = W @ scaling_diag_matrix`。
  6. 对 `W_scale` 做 `torch.linalg.svd(..., full_matrices=False)`。
  7. 截断后通过 `VT[:k, :] @ scaling_matrix_inv` 反 Whitening。
- 重要数值顺序：历史实现中 scaling 矩阵为 FP64，先在 FP64 求逆，再分别转 FP32。不要改成先转 FP32 再求逆，否则不是严格相同的数值路径。
- Rank 计算：
  - CLI 默认 `--ratio 0.2`，解析后执行 `args.ratio = 1 - args.ratio`，内部 retained ratio 为 0.8。
  - `k = int(m*n*retained_ratio/(m+n))`。
  - q_proj 4096×4096：k=1638。
  - up_proj 11008×4096：k=2388。
  - down_proj 4096×11008：k=2388。
- 结论：已明确原始 Whitening 的关键数据类型/运算顺序，以及 CLI compression ratio 与内部 retained ratio 的区别。
- 限制：代码审阅不等于完整复现；最终模型权重 dtype 还需沿模型替换路径核查。

### EXP-20261214-03：全 32 层模型双卡推理一致性

- 状态：成功（推理一致性验证）
- 脚本：`validate_full_32layer_2gpu.py`
- 日志：`validate_full_32layer_2gpu.log`
- 测试：sequence length 128/512。
- 结果：单卡/双卡 logits 相对误差为 0，Greedy next-token 一致。
- 结论：该模型分层双卡推理链路在所测输入下通过一致性验证。
- 限制：不是双卡 SVD，也不是双卡压缩执行。

### EXP-20261214-04：压缩 checkpoint 双卡推理一致性

- 状态：成功（推理一致性验证）
- 脚本：`validate_svd_2gpu.py`
- 日志：`validate_svd_2gpu.log`
- 结果：压缩 checkpoint 单卡/双卡前向 logits 误差为 0，next-token 一致。
- 结论：该压缩 checkpoint 的双卡推理链路在所测输入下通过一致性验证。
- 限制：不代表压缩算法本身已完整复现，也不代表双卡 SVD 已完成。

### EXP-20261214-05：双卡前向/反向与参数更新检查

- 状态：失败（参数更新检查未通过）
- 脚本：`train_validate_svd_2gpu.py`
- 日志：`train_validate_svd_2gpu.log`
- 结果：前向、有限 loss、反向和梯度检查通过；Loss=9.5040626526。
- 失败点：参数更新检查未全部通过；`lm_head` 抽查的 1024 个元素没有变化；最终判定 FAIL。
- 结论：不能写成双卡训练成功。需要定位优化器参数组、冻结状态、梯度流、更新步骤和抽查逻辑。
- 后续：保留失败日志；先做最小化参数更新诊断，不启动大规模训练。

### EXP-20261214-06：q_proj 最小二乘求解器诊断

- 状态：成功（求解器对照）
- 脚本/日志：`diagnose_qproj_solver.log`
- 配置：16 samples，sequence length 2048；X=(32768,1638)，Y=(32768,4096)，FP32，Rank=1638。
- CPU solve：约 0.92 s。
- GPU solve：约 0.18 s。
- 解相对差异：约 `6.6615e-05`。
- 残差：约 `7.308e-04`。
- 结论：该最小二乘求解器对照在所测配置下结果接近，GPU 求解耗时更低。
- 限制：这是最小二乘求解器比较，不是 TSQR-SVD，也不是完整层压缩实验。

### EXP-20261215-01：真实 LLaMA 第 0 层 Whitening TSQR 预检查脚本

- 状态：脚本准备完成；预检查运行结果待用户回传；真实 SVD 尚未执行。
- 脚本：`validate_llama7b_whitening_tsqr.py`
- 脚本长度：93 行；用户已检查末尾内容并报告 `python -m py_compile` 无报错。
- 配置：脚本内部 `GPU0=3`、`GPU1=4`，并断言 `torch.cuda.device_count() > max(GPU0, GPU1)`。
- 关键运行注意：当前脚本使用物理 GPU 索引 3、4，因此不要用 `CUDA_VISIBLE_DEVICES=3,4` 启动；该设置会将两张卡重映射为程序内的 0、1，导致索引 3、4 不存在并触发断言。
- 正确前置步骤：先运行 `nvidia-smi -i 3,4` 检查当前显存与进程，再在所有设备可见的环境中运行 `python validate_llama7b_whitening_tsqr.py`。
- 预检查目标：GPU 可见性、模型路径、Whitening 文件、CPU 模型加载、q_proj/up_proj/down_proj 权重 FP16、L FP64、L 形状和 Rank 配置。
- 预检查通过也只代表运行条件检查完成，不代表任何 SVD 已执行。

## 4. 重要代码与日志索引

历史工作目录：
`/home/xys/code/WZL/llm/svdllm/SVD-LLM`

已知脚本/日志路径（需在服务器端复核文件是否仍存在）：

| 路径 | 用途 |
|---|---|
| `SVDLLM.py` | 原始/用户修改版压缩主实现，禁止覆盖 |
| `SVDLLM_memdiag.py` | 单卡 Whitening 内存诊断 |
| `memdiag_logs/llama7b_256samples_gpu0.log` | 内存诊断日志 |
| `validate_tsqr_2gpu.py` | 小规模 TSQR 数值验证 |
| `validate_llama7b_layer0_whitening.py` | 第 0 层激活统计采集 |
| `validate_llama7b_whitening_tsqr.py` | 真实矩阵 TSQR 预检查脚本 |
| `validate_full_32layer_2gpu.py` / `.log` | 全 32 层双卡推理一致性 |
| `validate_svd_2gpu.py` / `.log` | 压缩 checkpoint 双卡推理一致性 |
| `train_validate_svd_2gpu.py` / `.log` | 双卡参数更新诊断（失败） |
| `diagnose_qproj_solver.log` | q_proj 最小二乘求解器对照 |
| `./tsqr_whitening_experiment/llama7b_layer0_whitening.pt` | 第 0 层 Whitening 统计缓存 |

## 5. TSQR 真实矩阵验证注意事项

- up_proj：11008×4096，可按行拆成两个 5504×4096 的 tall-skinny 分块，满足每块行数不少于列数的基本前提。
- down_proj：4096×11008，考虑先转置为 11008×4096 再做 TSQR；必须严格交换左右奇异向量角色，并核对反 Whitening 方向。
- q_proj：4096×4096 方阵，不能简单拆成两个 2048×4096 的宽矩阵块后直接套用标准 tall-skinny TSQR。需要独立设计分布式 QR/SVD，或先使用单卡基准。
- TSQR 基本流程：各 GPU 对本地行块 QR，聚合 R 后再 QR，对最终小矩阵做 SVD，再回代各块 U。
- 不要直接比较 U/V 元素；奇异向量存在符号不确定性和重复奇异值子空间旋转。重点比较奇异值、rank-k 重构、反 Whitening 后权重。
- 一次只处理一个矩阵，及时释放显存；先正确性，再测速度。
- 输出写入新的实验目录，不覆盖 checkpoint 或 Whitening 统计文件。

## 6. 下一步实验顺序

1. 先获取用户回传的 GPU 3、4 状态和真实矩阵 TSQR 预检查输出。
2. 若预检查失败，先修复环境/路径/索引问题，不执行 SVD。
3. 若预检查通过，先选 up_proj 做单矩阵正确性实验；保留单卡 SVD 参考结果。
4. 对 down_proj 先验证转置分解与反 Whitening 公式，再执行。
5. q_proj 单独制定方阵分布式方案，不套用不满足前提的行分块 TSQR。
6. 真实矩阵数值正确后，才评估时间、峰值显存和扩展性。
7. 真实层级验证完成后，再扩展至多层/全模型压缩基线。
8. 在 SVD-LLM 基线可信后，再继续 Swift-SVD、LEMS 与统一分配框架。

## 7. 统一实验模板

### EXP-YYYYMMDD-序号：实验名称

- 状态：计划中 / 运行中 / 成功 / 失败 / 部分完成
- 方法与版本：
- 论文/官方仓库 Commit：
- 本项目 Git Commit：
- 模型与权重版本：
- 数据集/校准数据及版本：
- 校准样本数、序列长度：
- Rank 候选集合/预算：
- 关键配置文件：
- 完整运行命令：
- GPU 型号、卡数、显存：
- Python / PyTorch / CUDA / Transformers 等版本：
- 随机种子：
- 开始/结束时间：
- 输出目录与日志路径：
- PPL / Accuracy：
- 参数量 / 模型大小 / 压缩率：
- FLOPs / 延迟 / 峰值显存 / 压缩时间：
- 与论文结果的差异：
- 失败错误原文（若有）：
- 结论（只写证据支持的内容）：
- 下一步：


### EXP-20261217-01：Hybrid TSQR-SVD 原型与 CPU 代数测试（代码准备阶段）

- 状态：**已实现但未验证**
- 分支：`feature/hybrid-2gpu-tsqr`
- 文件：
  - `server/SVD-LLM/hybrid_tsqr.py`
  - `server/SVD-LLM/test_hybrid_tsqr.py`
  - `server/SVD-LLM/HYBRID_2GPU_README.md`
- 实现范围：双路局部 QR、堆叠 R 的 QR/SVD、保留秩左奇异向量恢复、CPU 因子缓存、FP64 inverse -> FP32 cast、wide transpose factor swap、inverse whitening。
- 设计边界：只处理两块均满足 transformed rows >= output columns 的 tall-skinny 问题；q_proj square matrix 明确拒绝。
- 计划 CPU 命令：`python -m unittest -v test_hybrid_tsqr.py`（需在 `server/SVD-LLM` 目录执行）。
- 计划真实实验：第 0 层 up_proj，GPU 3/4 或用户指定的两张空闲 5090；对照单卡完整 SVD 的奇异值、白化后 rank-k 重构、反白化后权重重构；记录两卡峰值显存。
- 当前结果：没有 CPU 测试日志、没有 GPU 日志、没有真实权重分解结果；**不得标记为测试通过**。
- 当前环境限制：本次会话执行环境为 PyTorch CPU-only（2.10.0+cpu），无 CUDA，无法代替服务器测试。
- 下一步：先执行 CPU 测试；通过后仅运行 up_proj，不启动 32 层批量压缩。
