---
id: practices.demucs.entry
title: Demucs / HTDemucs 时频双分支 Host-Core 切分与交付经验
version: 4
stages: [s2_baseline_validation, s3_prepare_ptq, s4_structure_smoke, s5_qat, s6_export_final, s7_evaluate]
checkpoints: [s2.model_structure, s2.knowledge_route, s3.graph_import, s3.graph_alignment, s4.structure, s4.structure_recheck, s5.knowledge_route, s5.qat_eval, s7.sim_result, s7.board_result]
practice_tags: [demucs]
structure_tags: [graph-tracing, quantization-domain, passive-op]
suggested_parameters:
  optimizer: adamw
  observer_frozen: false
  dropout_frozen: true
  lr_scheduler: linear
---

## 现象

HTDemucs 等音频分离模型直接全图导出 ONNX 会引入 `STFT`、`iSTFT`、`DFT`、`HannWindow` 与复数张量，无法直接部署到 AXERA NPU；同时模型内部包含大量 Transformer、GroupNorm、GLU 与 GELU 模块。

## 成因

时频变换（STFT/iSTFT）与复数谱幅度/masking 属于信号处理前后处理，不应进入 NPU 量化子图；而模型主干中的融合算子与线性层需要配合通用算子替换和 Fused Pattern 才能满足 QuantONNX 规范。

## 判断顺序

1. 核对模型是否已拆分为 Host 预处理/后处理 + 纯实数双输入/双输出 Core（`freq_in [1,4,2048,216]`、`time_in [1,2,220500]` -> `freq_out [1,4,4,2048,216]`、`time_out [1,4,2,220500]`）。
2. 验证原始浮点权重 `strict=True` 加载（`0 missing / 0 unexpected / 0 shape mismatch`）以及 Host+Core 与原始 `HTDemucs(mix)` 的 eager 等价性。
3. 核对量化图中无 `STFT`/`DFT`/`HannWindow` 等浮点尾部，并按通用算子替换与 Fused Pattern 规则检查主干图。

## 修复

1. **Host-Core 边界切分**：STFT/iSTFT、复数谱幅度计算、归一化与 masking 保留在 Host；`HTDemucsCore` 仅包含实数张量计算，并绑定双输入/双输出 `[model.contract]`。
2. **通用算子替换与量化约定**：参见 [[structure.pt2e_op_replacements]]（`F.glu`、`F.multi_head_attention_forward` + 乘法缩放、精确 `F.gelu`、`GroupNorm`、静态位置编码，以及 linear 权重保持 **per-channel S8**）。
3. **QDQ 与编译规范化**：参见 [[structure.fused_patterns]] 与 [[structure.pulsar2_qdq_load]]，避免在权重转置或 `MatMul + Add(bias)` 之间强插冗余 QDQ / `Identity`。
4. **S5 优化器、量化域与高精度交付配方**：
   - Demucs 含 Transformer 与 GroupNorm 分支，**禁止沿用通用的 `sgd` + `observer_frozen: true` 默认值**（实测会比 `adamw` / 不冻结 observer 低 4–7 dB）。
   - 已验证可达成 `< 0.1 dB` 交付（FP32 `4.0292 dB` → S5 Converted `4.0068 dB` → S6 ORT `4.0270 dB` → S7 AX650 仿真 `3.9346 dB`，delta `-0.0945 dB`）的 W8A16 配方：
     - **量化域**：全局非对称 `U16` 激活（`eps=2**-23`）+ per-channel `S8` 权重；仅 attention `MatMul(activation, activation)` 输入沿 passive 链约束为对称 `S16`（`zero_point=0`），fused linear 保持 `U16` 输入，`Softmax -> MatMul` 保留 `Softmax` 输出 `U16` 并插入独立 `S16` Q/DQ 边界；
     - **LSQ 稳定化**：扩大校准集（16 首 train）、`raw min/max + 2.0x margin` 初始化并**冻结标量激活 LSQ qparam**（仅学习连续权重与 per-channel 权重 scale）；
     - **目标对齐与后处理**：原 FP32 Teacher 蒸馏 + 可微 SI-SDR 辅助 loss + 恒定低 lr（`2e-5`）+ SWA + 基于训练集校准分位（`q001`）的逐模块 outlier 裁剪（须联合验证）+ 导出前 S16 对称化（`zero_point=0`）。
   - 评估时注意 Host `iSTFT` 后处理在 CPU 与 CUDA 上存在约 `0.023 dB` 浮点差异，且 `prepared` 与 `host` 共享参数，做误差分析必须加载独立 FP32 参考模型（参见 [[stages.s5_qat.error_analysis]]）。
   - **进一步降位宽（W8A8 全局 + 扩大 U16）经验**：
     - **已验证交付方案 B3**（`sim_verified`）：Demucs Transformer 对全局 U8 的残差边界非常敏感，单独把 `encoder.0/decoder.3/tdecoder.3` 升 U16 时 S5 仅 1.1~1.2 dB；按 [[structure.bit_reduction]] 的边界审计，将全部 conv/time blocks（`encoder.0..3 / decoder.0..3 / tencoder.0..3 / tdecoder.0..3`）、Transformer `norm1/norm2/norm_out/linear1/linear2/gamma_1/gamma_2` 及残差 `Add`（`add_17..add_38`、`add_4`）纳入 U16（保留 attention MatMul S8、Softmax 边界），S3 PTQ `2.345 dB`（`verdict=acceptable`）后跑稳定 S5 配方，达成 S5 `3.976 dB` / S6 ORT `3.993 dB` / S7 AX650 仿真 `3.854 dB`（相对 FP32 `-0.175 dB`，模型 59.26 MB 缩减 `-11.2%`，MACs `-24.3%`，`max_cycle -6.7%`）。注意 B3 中相邻 U16 `linear1/linear2` 的共享边界把 46/56 个 Gelu 带回 U16，未能保住 8-bit Gelu 消除 LUT 偏置的收益（S6→S7 仍 `-0.138 dB`）。
     - **已验证交付方案 B9（S7 <0.1 dB 达成）**：hybrid 归因显示 B3 的 S7 cmodel 误差约 98% 来自单个 `encoder.0` 根 `gelu_3`（AX650 `qgelu_build_func` 仅在 Gelu 输入 16-bit 时走偏置 16-bit LUT）。只将该节点替换为 `x*sigmoid(1.702*x)`（U16 Mul+Sigmoid，其余 55 个 Gelu 与 B3 量化域不变），并按新增 2 个 Mul 后的 occurrence 将 3 个 clip key 映射为 `aten.mul.Tensor#41/#49/#59`，稳定 S5 后达成 S5 `3.985 dB` / S6 ORT `4.008 dB` / S7 `3.986 dB`，S7 相对 FP32 `-0.041 dB`，S6→S7 仅 `-0.021 dB`，模型 59.46 MB（较旧 W8A16 `-10.9%`）。
     - **FP32 权重成本感知深度归因（待 S4/S5 验证的更优候选方向）**：全网 FP32 算力 97.81G MACs 中 `cross_transformer` 占 59.6%（仅 `ffn linear1+linear2` 占 27.8%）。FP32 权重双向消融显示：Transformer 敏感度 94.6% 来自仅 22 个零 MAC `residual_add`，而 `ct:ffn`（27.16G MACs）与 `Gelu` 留 8-bit 几乎无损；卷积侧真正敏感的是 `freq_decoder decoder.0..3`（含内部 `dconv` 不可拆分）与 `encoder.0`，而 `tencoder.0..3`、`tdecoder.0..2`、`encoder.1..3` 留 8-bit 损失极小。后续追求更高加速比与 `<0.15 dB` 掉点时，优先在 S4 实测“保留 `ct:ffn`+非敏感卷积块为 8-bit、保护 `decoder.0..3`+`encoder.0`+`ct:residual_add`（及可选 norm/gamma/softmax）为 16-bit”方案（或整块 CT 仅 `ct:ffn` 留 8-bit 的低边界退路，并确保区域升级时 attention MatMul 升为对称 `S16`）。
   - **7.8 s 重训、听感“电流声”感知评测与 Host 频谱后处理经验**：
     - **改切段长度须重新 QAT/校准**：将部署长度由 5 s 扩至 7.8 s 时，沿用 5 s QAT 权重仅改导出 shape 会使相对同长度 FP32 掉点从 `+0.01~+0.04 dB` 扩大至 `-0.14~-0.21 dB`（绝对分数上升来自更长上下文对 FP32/量化双方的共同增益）；必须按新长度重新做 QAT/校准，并用**同口径 FP32**核对相对掉点。
     - **规避 SI-SDR 能量主导掩蔽**：整曲 SI-SDR/SNR 由大音量段主导，容易掩盖安静/弱音段的量化底噪（如 B3 低中频 `75–160 Hz` 虚假能量与高频嘶声）；须联合监测多分辨率 LSD（相对 `eps`）、quiet-frame 20% 残差 RMS/p95（含 `20–200 Hz` 与高频分频段）、A 计权及预加重残差 SNR。
     - **感知辅助 Loss 与 `pre_clip`/`post_clip` 多指标选型**：可接入默认关闭（权重 `0`）的 FP32 teacher 参考多分辨率 STFT（幅度 + 对数幅度）、逆能量加权 quiet L1 与预加重残差 Loss，先做同 seed 小规模对照确认无回退再跑完整训练；同时注意激活 quantile `post_clip` 虽略提主指标，但会使弱音段残差恶化 `1.2~2.7 dB`，选型须保留 `pre_clip.pt` 与 `post_clip.pt` 联合权衡（实测 7.8 s B3 选用 newloss `pre_clip.pt` 达成整曲 SNR `+2.63 dB`、LSD `-3.01 dB` 全面提升；B9 newloss `pre_clip` 感知更优但整曲 SNR 略退，按整曲 SNR 优先口径保留 baseline `post_refine_epoch_9.pt`）。
     - **Host 侧频谱幅度 LUT 后处理（补救手段与边界）**：可在不增加 AXModel CMM 与 NPU 推理耗时的前提下，将 B3/B9/W8A16 整曲 LSD 再降约 `2.1–2.4 dB`、quiet residual 再降 `1.0–1.4 dBFS`；但 LUT 无法恢复已丢失的量化细节，且会增加板端 Host CPU 后处理耗时（39 chunks 约 `58 → 97 s`），进一步压低失真仍需更高精度量化或更强 Loss 重训。

## 验证

- S2：验证 `strict=True` 权重加载、eager 等价性与 MUSDB18-HQ SI-SDR 基线。
- S3/S4：使用多输入/多输出导出（external data）并通过 `AXERA_QUANT_SPEC`（含 `pattern_exceptions`）与 `pulsar2 build`（`inputShapes: "freq_in:1x4x2048x216;time_in:1x2x220500"` 及 per-input tar 校准归档）。若 S4 Smoke / S5 训练使用动态 batch 真前向（`batch > 1`），`export_for_training()` 的 example batch 最小须取 `2` 并配合 `Dim("B", min=1, max=max_batch)`，同时保证产出的 checkpoint 可 `strict=True` 加载到静态 `batch=1` 部署图用于 `s4.structure_recheck` 与 `s5.qat_eval`。
- S5：核对 `training_config.json` 与实际训练脚本一致（`optimizer`、`observer_frozen`、`batch` 未被静默忽略），并按同一 `musdb18hq-test-center-5s-si-sdr-v1` 协议对比 Prepared 与 Converted 指标。W8A16 + `batch=4` 实测中，梯度累积（约 10 GB 显存，converted `3.1778`）与动态真 batch（约 36.5 GB 显存，converted `3.1544`）最终量化精度相近，应结合 GPU 显存余量选择。
- S7：除整曲 SI-SDR/SNR 外，同步核对同口径 FP32 下的多分辨率 LSD、quiet-frame 残差及分频段感知指标；若启用 Host 侧频谱后处理，须同时记录板端 Host postprocess 耗时与本地/板端输出一致性。

## 相关

[[structure.pt2e_op_replacements]]、[[structure.fused_patterns]]、[[structure.pulsar2_qdq_load]]。
