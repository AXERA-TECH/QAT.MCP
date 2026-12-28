---
id: structure.concat_scale_conflict
title: 多分支 Concat 激活范围冲突时的网络结构改造
version: 1
stages: [s2_baseline_validation, s3_prepare_ptq, s4_structure_smoke, s5_qat, s6_export_final]
checkpoints: [s2.model_structure, s2.knowledge_route, s3.quant_domain_profile, s3.structure_preflight, s4.structure, s4.structure_recheck, s5.qat_eval, s6.output_contract]
structure_tags: [quantization-domain, requant]
symptoms: [qparam_mismatch, requant_nodes_present]
findings: [s4_requant_nodes_remaining, s4_requant_source]
---

## 现象

模型中多个分支（如多尺度特征、多预测头、回归与分类分支或异构子分支）通过 `torch.cat` / `Concat` 拼接时，各分支激活动态范围差异过大（常见 `>= 3x–5x` 甚至跨数量级），导致：

- 共享同一量化参数后，小范围分支有效量化精度严重坍缩、PTQ/QAT 精度掉点；
- 或导出图中在该 `Concat` 周边插入大量跨分支重标定（`_requant` / 冗余 Q-DQ），增加部署开销与量化误差。

## 成因

1. **量化 Concat 的共享量化域约束**：NPU 后端通常要求 `Concat` 的所有输入分支与输出共享同一套 `(scale, zero_point)`；否则必须插入额外 requant 节点。
2. **大范围分支主导量化步长**：合并后的 `scale` 由动态范围最大的分支决定（`scale ≈ max_branch_range / (qmax - qmin)`），小范围分支的有效位宽被成倍压缩（例如 4.9× 范围差相当于直接损失约 2.3 bit 有效精度）。
3. **非必要的图内拼接**：位于网络末端的 `Concat`（如多尺度检测/分割预测头）往往只为方便 Loss 或后处理组装张量，并不参与后续 NPU 计算，留在量化图中会无谓制造量化域冲突。

## 判断顺序

1. **量化域与分布诊断（S3）**：运行 `qat_quant_domain_profile` 或统计该 `Concat` 各输入分支的 `min/max`、`absmax`、高分位值（如 `p99.9`）与 `scale` 比值（`max_scale / min_scale`），确认是否存在显著范围冲突。
2. **结构与误差归因（S4–S5）**：结合 `s4.structure` 的 `qdq_redundancy` / `_requant` 来源与 `qat_error_profile` 的分段/逐分支误差，确认掉点或 requant 确实源自该 `Concat`。
3. **判定 Concat 类型**：
   - **末端汇总型**：`Concat` 之后无 NPU 计算算子（仅接 `view`/`reshape`/`permute` 或直接作为模型输出）；
   - **中间融合型**：`Concat` 之后仍有 `Conv`、`Linear` 等 NPU 计算算子消费拼接结果。

## 修复

该类改动属于 `network_structure` / `model_forward` 范畴，须在 **S2 隔离 workspace** 内按以下路径改造，严禁破坏原始权重兼容性：

### 1. 末端汇总型 Concat（首选：拆分为独立多输出，移出 NPU 量化图）

- **前向拆解**：移除网络核心 `forward()` 末端的 `torch.cat`，改为按分支/尺度返回独立张量列表或有序多输出（例如增加 `concat_flag=False` 或部署导出开关），**不改变任何可学习层的参数名与形状**，保证原始浮点权重 `strict=True` 加载（`0 missing / 0 unexpected / 0 shape mismatch`）。
- **训练 Loss 梯度等价**：在 **NPU 量化图之外** 的 Loss 入口处，先将多输出重新 `torch.cat` 汇合，再走原始 Loss 逻辑。这样既消除量化图内 `Concat` 冲突，又保证训练梯度、正负样本分配与原模型完全数学等价（避免逐分支独立算 Loss 引入分布偏移或误差放大）。
- **Host 推理与契约同步**：在推理/验证/导出 wrapper 中按独立多输出接收各分支，在 Host 浮点侧（反量化之后）执行拼接或逐分支独立解码，并同步更新 `[model.contract]` 的输出名称、顺序与 shape。
- **效果**：各分支获得独立输出 `(scale, zero_point)`，零新增参数、零增加 NPU 计算量，彻底消除末端跨分支 scale 挤占与冗余 Q-DQ。

### 2. 中间特征融合型 Concat（无法直接移出 NPU 图时的结构改造）

- **按分支拆解消费算子**：当下游为 `Concat -> 1x1 Conv / Linear` 时，可按输入通道切片将其等价拆分为各分支独立的 `Conv_i` / `Linear_i`（保留原权重对应切片），再通过 `Add` 汇总；注意仍需检查 `Add` 输入量程是否对齐，并在 S2 验证与原结构数值等价。
- **等价重参数化拉齐量程**：若各分支存在稳定量级差且上下游均为线性/Conv/BN 结构，可将平衡系数等价吸收到上游权重/BN 与下游权重中（数学等价缩放），使进入 `Concat` 前各分支激活幅度处于同一量级，再对 `Concat` 启用 `share_qparam=true`。
- **局部升位宽兜底**：若中间 `Concat` 拓扑复杂无法无损拆解且精度仍受限，仅对该 `Concat` 及紧邻敏感输入/输出局部升至 16-bit（如 `U16`），并在 S4 复查是否引起高 bit 区域扩散或新增 requant（参见 [[structure.bit_reduction]]）。

## 验证

- **S2（改造必过）**：
  1. 原始浮点 checkpoint `strict=True` 加载通过（`missing=0 / unexpected=0 / shape_mismatch=0`）；
  2. 改造后的模型在 Host 侧重新拼接输出后，与原始网络在随机输入及真实样本上满足 eager 等价性；
  3. 同步更新 `[model.contract]`，重跑 `s2.model_structure`、`s2.float_onnx` 与浮点基线核对。
- **S3–S4**：复跑 `s3.graph_alignment` 与 `s4.structure`，确认原 `Concat` 处的 `_requant` 与冗余 Q-DQ 消除，各独立输出分支的 `scale` 与其自身真实动态范围匹配；训练态验证 Loss 数值与原版一致。
- **S5–S7**：确认 QAT、`convert_pt2e`、ORT 与板端 AXModel 精度恢复，且 Host 解码输出格式与原始交付口径一致。

## 相关

[[structure.requant]]、[[structure.output_contract]]、[[structure.bit_reduction]]、[[structure.graph_tracing]]、[[practices.ultralytics.entry]]。
