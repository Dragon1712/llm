# CHANGELOG.md — 代码与文档变更记录

## 2026-12-15：初始化项目记忆

- 类型：文档初始化。
- 内容：根据已有项目对话整理项目总纲、状态、技术知识、决策、实验台账、问题清单和交接说明。
- 代码修改：无。
- 仓库代码核验：无；本次会话未挂载 SVD-LLM 仓库。
- 备注：本记录不代表任何算法代码已实现或实验已完成。

## 后续变更模板

### YYYY-MM-DD：变更标题
- Git Commit：
- 修改文件：
- 修改类型：新增 / 修改 / 删除 / 重构 / 配置
- 变更原因：
- 关键实现：
- 兼容性/风险：
- 测试命令：
- 测试结果：
- 回滚方式：


## 2026-12-17：建立混合双卡 TSQR 独立原型

- 分支：`feature/hybrid-2gpu-tsqr`
- 基线 Commit：`5246c8303b5e2c2f78ad476717b1380c988cae9c`
- 新增：`server/SVD-LLM/hybrid_tsqr.py`（独立 TSQR-SVD 执行器）。
- 新增：`server/SVD-LLM/test_hybrid_tsqr.py`（CPU 小矩阵代数测试）。
- 新增：`server/SVD-LLM/HYBRID_2GPU_README.md`（用法和实验门槛）。
- 未修改：原始 `SVDLLM.py`、原始组件、已有 checkpoint、缓存和历史日志。
- 测试：本轮未执行 CPU 单元测试；无 CUDA 设备，未执行 GPU 测试。
- 风险：真实 LLaMA up_proj/down_proj 的数值一致性、CPU RAM、两卡峰值显存、实际并行重叠和性能仍待实测。
- 回滚：不合并该分支即可保留 main 原样；如需撤销原型，仅在该分支删除新增三个文件。
