---
id: stages.s5_qat.error_analysis
title: QAT 误差画像、参考模型隔离、逐层消融与激活 Outlier 分位裁剪
version: 4
stages: [s5_qat]
checkpoints: [s5.knowledge_route, s5.train_advice, s5.qat_eval, s5.error_profile, s5.diagnose]
findings: [s5_metric_drop, s5_qat_eval_failed, s5_qat_scope_accuracy_drop]
symptoms: [qat_validation_drift, qat_best_selection_mismatch]
---

## 现象

S5 QAT 指标相对 S2 FP32 基线存在难以通过常规调参（学习率、epoch、优化器）继续压低的残差，或局部指标被少数异常样本主导，无法判断掉点究竟来自权重漂移、激活量化截断（clipping）、舍入噪声（rounding）、QDQ 边界还是 Host 前后处理差异。

## 成因

1. **参考模型混淆**：PT2E `prepare_model()` 返回的 `prepared` 模型常与 `host` 模型共享参数；加载 QAT checkpoint 后直接评估 `host`，会把“同 QAT 权重的 exact float”误当成“原始 FP32 基线”。
2. **局部噪声与传播误差混淆**：只看节点输出相对误差（传播后）会把下游大模块（如 Transformer/Decoder）误判为主因，而真正的局部噪声源往往在上游单个重尾激活层。
3. **极端 Outlier 污染动态范围**：使用 `raw min/max` 校准时，极少数离群值可能把量程拉宽至校准分位（如 `q001`）的数倍乃至十几倍，导致 `U4`/`U8`/`S8`/`U16`/`S16` 绝大多数正常激活的有效分辨率被严重浪费；反之，若 LSQ 步长过大导致量程坍缩，则产生接近 100% 能量的 clipping 误差。
4. **Host 前后处理设备差异**：STFT/iSTFT、复数运算、重采样等 Host 前后处理在 CPU 与 CUDA 上存在可观的浮点实现差异，若不拆分容易误判为量化误差或 ONNX 导出回归。

## 判断顺序

1. **参考模型隔离与口径核对**：
   - 使用独立加载的原始 FP32 模型实例计算基线，并显式记录参考权重哈希；**禁止复用与 `prepared` 共享参数的 `host` 实例**。
   - 拆分 **Host 前处理 / Core / Host 后处理** 在 CPU 与 CUDA 上的组合评估，确认 CPU/CUDA Host 差异幅度，避免将其计入模型量化误差。
   - 评估汇总必须同时报告 **mean + median + worst + 异常样本子集**，防止近静音/极值样本主导均值。
2. **三段式端到端误差分解**（同设备、同协议）：
   - 对比 `原始 FP32` → `同 QAT 权重 exact float（关闭全部 fake-quant）` → `QAT prepared（开启 fake-quant）`：
     - `原始 FP32 → exact float` 量化 **QAT 权重漂移**；
     - `exact float → QAT prepared` 量化 **伪量化残差**。
3. **局部量化噪声 vs 传播误差分离，以及边界 quantizer 归属审计**：
   - 节点级对齐（FX/ONNX）用于定位“首个显著偏差层”；
   - 逐 `fake_quant` 模块 hook 输入/输出用于度量 **局部注入噪声**，并拆分为 **clip error energy 占比** 与 **rounding 误差（`step / std`）**，按 `op / layer / block / branch` 分别聚合。注意 passive `dropout`/`reshape`、`gamma` 标量常数、constant fake-quant 容易因 `nn_module_stack` 缺失被归入 `other`，必须补充 producer/consumer 邻接映射。
   - **不要把局部 rel_l2 排名当成唯一依据**：分别评估 PTQ（FP32 权重）与 S5（QAT 权重）的开关消融。训练后权重已与量化噪声共适应，关闭某些高局部误差分支可能反而变差；PTQ 阶段关闭目标 FQ/block 的增益更适合定位应升 16-bit 的敏感区。
   - **边界 quantizer 归属**：块内算子/子模块改为 16-bit 时，必须沿 FX/ONNX 的 `Q/DQ` 链检查块输入来自哪个 producer；Residual `Add`/`Concat`/skip/`Transpose` 输出上的全局 8-bit quantizer 可能位于目标子模块边界之外（例如 `add -> Q(U8) -> transpose -> Q(U16) -> norm`）。只改子模块内部 qspec 不会改变该边界 U8 quantizer；应将显式 Residual/Join 节点一并纳入 16-bit 区域，并在 prepared 图核对节点级 `quant_min/quant_max` 和实际连接。
   - 若 S5 精度停滞且候选 16-bit 区域未覆盖上述边界/block，优先用**固定校准子集/验证协议的增量 PTQ screen**（基线→内部→追加 Add 边界→扩大上下游 block）筛选区域，再决定是否投入正式 S5 重训；PTQ 仍为 `qat_required` 或明显低于基线时，不应期待低 lr 稳定配方自动恢复。
   - 审计 **标量/常量 fake-quant**（如 attention 缩放常量）是否被误量化或截断，以及 **LSQ/PTQ qparam 来源差异**（记录每个 observer 初始化来源与学习后漂移比例）。
4. **激活 Outlier 动态范围与对称 qparam 有效范围审计**：
   - 在训练集校准数据上并列统计每个激活模块的 `raw min/max` 与校准分位数（`q0001 / q001 / q01`）宽度比（优先筛查 `raw / q001 >= 4` 的重尾模块）。
   - 对 `per_tensor_symmetric` 的 S8/S16 quantizer，额外记录 `qscheme`、`zero_point` 与 FakeQuantize 前向实际生效的 `effective_zero_point`/`effective_qrange`：symmetric qscheme 前向强制 `zero_point=0`，若分位裁剪仍按 affine `(hi-lo)/(qmax-qmin)` 写 scale，非对称范围（尤其 Softmax 非负输出 `[0, hi]`）会只覆盖一半量程并放大 clip 误差；必须按 `extent=max(|lo|,|hi|)`、`scale=extent/qmax` 校验和修正，且导出前统一对称化。
5. **同 Checkpoint 开关/范围/双向位宽消融验证**：
   - 在不重训的前提下，对同一 checkpoint 按模块 / block / branch 开关 fake-quant、调整 range 或执行**双向位宽消融**（基于 FP32 权重：从全局 8-bit 正向 `promote_16bit` 寻找零/低 MAC 高收益敏感集，从全局 16-bit 反向 `demote_8bit` 寻找可安全降 8-bit 的重算力大块，同时验证块内子结构如 GLU/GroupNorm/LayerScale 是否可拆分），确认归因与真实指标收益一致后再投入重训。
   - **PT2E `FusedMovingAvgObsFakeQuantize` 消融同步陷阱**：对 PTQ 模型做临时位宽/范围消融时，`FusedMovingAvgObsFakeQuantize.forward()` 实际读取 `activation_post_process.quant_min/max/min_val/max_val` 与 `is_symmetric_quant`；仅改模块顶层 `quant_min/quant_max/scale/zero_point` 会导致所有消融结果恒定无效。必须同步 observer 状态并保护对称有符号算子（`S8` 升 16-bit 时必须升为对称 `S16`，禁止覆写为非对称 `U16`），建议直接调用 `error_profiler.run_cost_aware_group_ablation()` 与 `audit_prepared_graph_boundaries()`。

## 修复

1. **若局部误差以 Outlier Clipping 为主（clip energy 占比高、scale 漂移/变负）**：
   - 优先检查 LSQ 激活 scale 步长（尤其 16-bit 激活小 scale 易被绝对 lr 拉偏，4/8-bit 同样需防止 scale 坍缩）：必要时冻结标量 activation `scale/zero_point`（`ax_quantizer_lsq.freeze_activation_qparams()`）或使用 `clamp_lsq_scales()` 下界保护，扩大校准样本覆盖并采用 `raw min/max + safety margin (1.5~2.0x)`（`copy_ptq_qparams_to_lsq(..., use_raw_minmax_for_activation=True, activation_range_margin=2.0)`）。
2. **若局部误差以极端 Outlier 浪费分辨率为主（`raw / q001` 极大）**：
   - 对高宽度比候选模块（优先关注 Softmax/Attention、GLU、GroupNorm/LayerNorm、重尾 Conv 输出）基于 **训练集校准分位数** 做 **逐模块单点消融筛选**；
   - **必须联合验证**：同一传播链上（尤其是 `Softmax` unsigned 输出 `U8`/`U16` 与下游 `MatMul` signed 输入 `S8`/`S16` 边界）相邻模块的裁剪行为可能相反，禁止全局一刀切，且组合后必须重新评估剔除负交互项；
   - **导出前强制对称化对称有符号边界**：对 `S16` 或 `MatMul`/`GridSample` 的 `S8`/`S16` 边界做分位裁剪后可能引入非零 `zero_point`，导出前必须调用 `ax_quantizer_lsq.symmetrize_signed_activation_quantizers()` 恢复 `zero_point = 0`，避免 Pulsar2 `AxQuantizedMatMul` 编译失败（常规非对称 `S8` 层不受影响）。
3. **若误差以 QAT 权重漂移或异常样本为主**：
   - 引入原 FP32 Teacher 蒸馏 + 与评估指标对齐的辅助 loss（如可微 SI-SDR / 任务感知 loss）+ 恒定低学习率 + SWA（多末期 checkpoint 权重与 qparam 平均）。

## 验证

所有误差画像与消融必须绑定 `checkpoint`、`quant_config`、参考 FP32 权重哈希与评估协议；裁剪配方必须从训练集校准统计推导（禁止在测试集上拟合 range），并在同一验证协议上复核 `Prepared`、`Converted (QuantONNX)` 与 S7 仿真一致性。若目标是消除 16-bit 非线性 LUT 偏置（如 Gelu/Erf），必须检查 S6 编译图 `quant_axmodel.onnx` 中相应 `AxQuantized*` 算子的实际 dtype 计数，并用 S7−S6 差值确认；相邻 16-bit Linear/Norm 的共享边界可能让本应保持 8-bit 的算子重新变成 16-bit，需要显式隔离其 U8 输入/输出 Q/DQ。

## 相关

[[stages.s5_qat.accuracy_tuning]]、[[stages.s5_qat.metric_drop]]、[[structure.quant_spec]]。
