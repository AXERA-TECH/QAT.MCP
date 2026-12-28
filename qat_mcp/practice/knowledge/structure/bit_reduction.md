---
id: structure.bit_reduction
title: 面向 NPU 性能的通用位宽缩减与混合精度优化流程
version: 3
stages: [s3_prepare_ptq, s4_structure_smoke, s5_qat]
checkpoints: [s3.quant_domain_profile, s3.quant_config, s3.ptq_baseline, s4.pulsar2_compile, s5.error_profile, s5.qat_eval]
structure_tags: [quantization-domain, requant]
---

## 适用场景

当模型在较高位宽基线（例如全图 `W8A16` 或 `W8A8`）下已验证可交付，但需要在 AXERA NPU 上进一步降低推理延迟、减少 DDR 访存带宽、压缩模型体积或规避片上 OCM tiling 限制时，按本流程系统性缩减激活与权重位宽，搜索精度与性能的帕累托最优解。

## 位宽缩减的两条正交主线

在 `AXERA_QUANT_SPEC` 合法量化域（激活 `U4`/`U8`/`S8`/`U16`/`S16`，权重 per-channel 对称 `S4`/`S8`）内，优先按收益与风险分层推进：

1. **激活降位宽（主降算力耗时与中间特征图 DDR 带宽）**：
   - **阶梯 1（全局 8-bit + 局部 16-bit）**：全局默认激活采用 `U8`（或非对称 `S8`），`MatMul(act, act)` 与 `GridSample` 使用对称 `S8`；仅对 `qat_quant_domain_profile` / `qat_error_profile` 证实的少数重尾、大动态范围首尾/瓶颈块保留 `U16`/`S16`。
   - **阶梯 2（全图 8-bit + Outlier 裁剪）**：若 NPU 耗时分析显示留存在 16-bit 的大分辨率/高算力块仍是延迟瓶颈，则结合校准分位（如 `q001`/`q999`）outlier 裁剪与稳定低 lr 蒸馏 QAT，尝试将该块也压入 8-bit。
   - **阶梯 3（局部 `U4` 探索）**：仅在 `AXERA_QUANT_SPEC` 允许的 `Conv` / `ConvTranspose` / `Gemm` 上，对局部 SQNR 裕度充足的中间层尝试 `U4` 激活。
2. **权重降位宽（主降模型体积与权重 DDR 访存带宽）**：
   - 权重仅支持 per-channel 对称 `S8` / `S4`（不支持 16-bit）。
   - 对参数量大、访存受限的模块（如 Transformer `Linear`/FFN、大通道 `Conv`），优先尝试局部 `S4` 权重（`W4/W8` 混合），再视精度余量扩展到全局 `W4`。

## 标准执行流程（先测性能上限，再投训练成本）

1. **隔离新运行与基线锁定**：
   - 为每次位宽缩减方案创建新的独立 workspace，保留原高精度基线（S2 FP32 与已交付的高位宽 `axmodel`）及相同评估协议。
2. **FP32 激活域采样、算力成本画像与双向消融定位（零训练成本）**：
   - 在 S3 运行 `qat_quant_domain_profile`（`policy="balanced"` 或 `"throughput_first"`），采样真实 FP32 激活的 `min`/`max`/`non_negative_ratio`/`raw_to_q001_ratio`、各候选域 SQNR 以及逐模块 `macs`/`activation_elements` 成本分布，严格区分**重算力矩阵/卷积块**（如 Transformer FFN `Linear`、大通道 `Conv`）与**几乎零 MAC 的逐元素/规约算子**（残差 `Add`、Norm、LayerScale `Mul`、Softmax）。
   - **优先保护零 MAC 残差流，保留重算力子层在 8-bit**：在 Pre-Norm / LayerScale 残差架构（`x_{l+1} = x_l + gamma * sublayer(norm(x_l))`）中，主干残差流 `Add`（0 MACs）一旦降为 8-bit，其量化步长会淹没小幅 `gamma * sublayer` 更新并在多层间累积；相反，经过归一化的重算力子层（如 FFN `Linear` 与 `Gelu`）在 8-bit 下通常损失极小且可保持高 8-bit MACs 占比与 8-bit 非线性算子优势。
   - **FP32 权重双向消融（Forward 递进 + Reverse Leave-One-Out）**：在无 S5 权重漂移与共适应干扰的 **FP32 权重**上，分别从全局 8-bit 正向升 16-bit（按 `delta / MACs` 帕累托排序定位最小 16-bit 敏感集）与从全局 16-bit 反向单块降 8-bit（识别可安全降 8-bit 的大算力块，并验证含 GLU/GroupNorm/LayerScale 的块是否可拆分）。注意：若使用 PT2E `FusedMovingAvgObsFakeQuantize` 做临时位宽切换消融，**必须同步修改其内部 `activation_post_process` 的 `quant_min/quant_max/min_val/max_val` 并关闭 observer**（可直接复用模板 `error_profiler.run_cost_aware_group_ablation`），仅改模块顶层字段会被 `forward()` 静默忽略。
   - 若已有低位宽历史 checkpoint，在 S5 运行 `qat_error_profile`，严格区分**局部量化噪声**与**传播误差**，并拆分**权重漂移 vs 伪量化残差**。
3. **块级切分与编译/性能先验验证（S4 先于 S5）**：
   - 生成候选混合精度 `s3.quant_config` 并跑 `s3.ptq_baseline` 检查零训练起步精度。
   - **先做低成本 PTQ 区域筛选，再投 S5 训练**：固定校准子集与验证协议，逐级比较
     `全局 8-bit 基线 → 仅扩大目标块内部 → 追加边界 Join/Residual Add → 扩大上下游块`
     的 PTQ 指标（N=50/同一 test 子集）；候选区域 PTQ 仍未达到 `acceptable`（如相对基线
     掉点 >2 dB）时，优先继续审计 U16 边界与算子覆盖，而不是直接投入长 QAT。
   - **边界 quantizer 归属审计（关键避坑）**：只把目标子模块/算子改为 16-bit，并不保证其
     输入的 FakeQuantize 也变为 16-bit。块内部节点与其上游 producer（Residual `Add`、
     `Concat`、skip、passive `Transpose/Reshape`）之间可能残留全局 8-bit quantizer；
     必须沿 FX/ONNX 的 `Q/DQ` 链检查每个目标块的输入/输出 quantizer dtype，将残余 join/
     residual `Add` 节点显式纳入 16-bit 区域，并用 `s4.structure` 的 dtype 统计与
     PTQ 消融（临时关闭目标 quantizer）确认边界已覆盖。
   - 尽早在 S4 跑通 `s4.structure` 与 `s4.pulsar2_compile`，对比目标 `axmodel` 与高位宽基线在 NPU 侧的**延迟、吞吐、模型体积与 OCM/DDR 占用**，确认提速达到预期后再启动耗时较长的 S5 正式 QAT；同时检查 `qdq_redundancy` 中 `DQ->Identity->Q`、`passive_chain_qdq` 与编译图算子 dtype 是否受控。
4. **稳定 S5 QAT 微调与后处理**：
   - 复用稳定训练策略（低学习率、输出/特征蒸馏、SWA、按位宽区分 observer `eps`：16-bit 用 `2**-23`，4/8-bit 用 `2**-12`）。
   - 若出现局部重尾导致 8-bit 分辨率坍缩，优先使用 `qat_error_profile` 的 `ablation` 模式对候选模块做隔离分位裁剪验证，再固化到 S5 流水线。
   - 导出前仅对 `S16` 与 `per_tensor_symmetric` 有符号量化器执行对称化（`zero_point == 0`），保留常规非对称 `U8`/`S8`。
5. **S6/S7 端到端闭环验收**：
   - 核对 QuantONNX 的 `qdq_redundancy`（确认 `requant_Identity` 与 `u4_unsupported_op_inputs` 受控），完成 S6 最终编译与 S7 仿真/板端精度及性能双验收。

## 硬件与编译器关键约束

- **残差/跳连同域对齐（避免 `AxQuantizedAdd` 编译失败）**：U-Net、ResNet、FPN、Transformer 残差等 `Add`/`Concat` 汇合点的输入分支应保持同一位宽域（同 8-bit 或同 16-bit），按“对称层级/完整 Block”切分，避免单层零散升 bit。
- **控制 `requant Identity` 边界数量与块级退路权衡**：块级切分可将全图位宽切换边界控制在个位数；若出现数十至数百个 `DQ -> Identity -> Q` 转换，会严重吞噬 8-bit 带来的 NPU 提速。精细残差流 16-bit 方案虽可最大化 8-bit MACs 占比，但可能增加边界转换；扩大 U16 区域后若 `dq_to_identity_to_q` 或 `passive_chain_qdq` 导致 S4 `max_cycle` 劣于预期，应对比“整块 16-bit + 仅重算力 FFN/非敏感卷积块留 8-bit”的低边界退路方案，以 Pulsar2 实际 `max_cycle` 为准。
- **区分 Attention `MatMul` 与 Fused `Linear`，区域升级须保护对称有符号域**：`MatMul(act, act)` 与 `GridSample` 降到 8-bit 时必须用对称 `S8`（`zero_point == 0`）；若扩大 16-bit 区域覆盖包含这些算子的整块，必须把区域内原 `per_tensor_symmetric` `S8` 升级为对称 `S16`（`qmin=-32767, qmax=32767, zp=0`），**禁止**覆写为非对称 `U16`；`nn.Linear` 导出的 `MatMul(act, const_weight) + Add(bias)` 跟随全局激活域，不要误套 attention 规则。
- **对称量化器的有效范围审计**：`per_tensor_symmetric` 的 FakeQuantize 前向会强制 `zero_point=0`；若对其套用普通 affine 的 `(hi-lo)/(qmax-qmin)` 分位裁剪公式，非对称输入范围（尤其 Softmax 非负输出）会被压成半幅/近似一半量程，导致有效 clip 误差被低估。审计每个对称 S8/S16 quantizer 的 `effective_zero_point`/`effective_qrange`，必须按 `max(|lo|,|hi|)/qmax` 设置 `scale` 再导出对称化；常规非对称 U8/S8 保持原 affine 公式。
- **关注 16-bit 非线性 LUT 特性与编译图 dtype**：部分 16-bit 非线性算子（如 `Gelu`、`Erf`）在 NPU backend 上使用分段 LUT 近似，降到 8-bit 时不仅提速，还可能消除特定 16-bit LUT 的系统性偏置。但相邻 16-bit Linear/Norm 的共享 Q/DQ 边界可能把本应保持 8-bit 的非线性算子边界“带回”16-bit；S6 编译后必须检查 `quant_axmodel.onnx` 中 `AxQuantizedGelu`/`Erf` 等算子的实际 dtype 计数，并结合 S7−S6 差值验证是否真正消除 LUT 偏置。若 hybrid 归因显示偏置集中在少数/单个 LUT 敏感节点，而把该节点降为 8-bit 输入会损害精度，可改为只在该节点替换为高精度的等价/近似算子分解（保持 U16 activation 与其余 8-bit 区域），并重新映射因新增算子改变 occurrence 的 clip key；最终以 S7−S6 残差与 S7 相对 FP32 delta 验证。

## 验证

1. S3：`qat_quant_domain_profile` 的 `profile_summary.constraint_violations` 为空；`s3.ptq_baseline` 记录同口径 PTQ 起步指标，并核对候选 16-bit 区域在 prepared 图中的实际 dtype/边界 quantizer 覆盖。
2. S4：`s4.structure` 的 `qdq_redundancy` 确认 `requant_Identity` 数量受控、`attention_matmul_asymmetric_inputs == 0`、`u4_unsupported_op_inputs == 0`；`s4.pulsar2_compile` 通过并确认 NPU 延迟/模型体积收益符合预期；S6 编译后检查 `quant_axmodel.onnx` 中关键非线性算子实际 dtype。
3. S5–S7：`s5.qat_eval`、S6 QuantONNX ORT 与 S7 仿真/板端指标均满足交付容差，且相对高位宽基线取得可度量的推理性能或带宽收益；同时记录 S6→S7 数值差以区分导出回归、LUT/编译近似和真实精度落点。

## 相关

- [[structure.quant_spec]]
- [[stages.s5_qat.error_analysis]]
- [[stages.s5_qat.accuracy_tuning]]
