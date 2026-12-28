---
id: structure.pulsar2_qdq_load
title: Pulsar2 加载 QuantONNX 时的 KeyError 与常量 Div 失败
version: 1
stages: [s4_structure_smoke, s6_export_final]
checkpoints: [s4.pulsar2_compile, s6.convert_axmodel]
findings: [s4_pulsar2_compile_failed, s6_convert_axmodel_failed]
structure_tags: [quantization-domain, requant, passive-op]
symptoms: [requant_nodes_present, qdq_chain_q_dq_q]
---

## 现象

`pulsar2 build` 在量化配置加载或 PPQ 阶段失败，常见报错包括：
- `AxLoadQDQConfigPass.search_quant_tensor_config` 抛出 `KeyError`（例如 `KeyError('transpose')`）；
- `Div` 算子转换报 `float() argument must be a string or a real number, not 'NoneType'`；
- fused `MatMul + Add(bias)` 中的 `Add` 报 `ValueError: Can not feed value to operation ..., expects exact 2 inputs, however 1 was given`（或 `Op Execution Error: add ... - inputs:['mm']`）。

## 成因

1. **`Identity`（如 `requant_Identity`）导致张量名失配**：`eliminate_qdq.py` 先按 ONNX 原图张量名收集 `tensor_configs`，随后 PPQ 优化会消除 `Identity`，使下游算子输入名回退到 `Identity` 上游张量名，查找失败。
2. **带扇出的连续 `Q -> DQ -> [Q, ...]` 链**：`fuse_qdq_qdq_to_qdq` 仅融合一对一链；多分支扇出的前置 `Q -> DQ` 会在收集 `tensor_configs` 后被 `eliminate_naive_qdq_node` 删除，导致下游算子输入名变化。
3. **常量 `Div` 缺少双输入 scale**：`axera_morph.py` 未将 `Div` 列入多输入配置白名单，`Div(x, quantized_constant)` 的常量输入 scale 为 `None`。
4. **fused `MatMul + Add(bias)` 间无 QDQ 且 bias 经 `DQ` 输入**：Pulsar2 `eliminate_qdq.py` 的 `attach_qdq_one_node_info()` 仅匹配 `Q -> DQ -> Add -> Q -> DQ` 才会调用 `revert_initializer_to_node()` 把 bias `DQ` 还原为 FP32 parameter；当 `MatMul` 与 `Add` 之间无 QDQ 时，未匹配的 bias `DQ`（无论是 `Q(fp32)->DQ` 还是折叠后的 `int8->DQ`）会被 `eliminate_dq_node()` 直接删除，导致 `Add` 只剩 1 个输入。

## 判断顺序

1. 检查 QuantONNX 中是否存在 `requant_Identity` 或 `Q1 -> DQ1 -> Q2` 链（含多消费者扇出）。
2. 检查图中是否存在第二输入为常量或 `Q/DQ` 常量的 `Div` 节点，以及未折叠的 `Q(initializer) -> DQ`。
3. 检查 `MatMul -> Add(bias)` 之间是否无 QDQ，同时 `Add` 的 bias 输入仍来自 `Q/DQ`（或 standalone `DQ`）而非直接 FP32 initializer。

## 修复

在送入 Pulsar2 前调用 `axera_quant_graph.repair_quant_onnx`（或等价规范化 pass）：
1. 绕过并移除无语义 `Identity` 节点；
2. 折叠所有仅喂给 `QuantizeLinear` 的 `Q1 -> DQ1`（含扇出）；
3. 将 `Q(initializer) -> DQ` 折叠为量化整数 initializer + `DQ`；
4. 将 `Div(x, quantized_constant)` 转换为 `Mul(x, 1 / constant)`；
5. 对 fused `MatMul + Add(bias)` 路线，避免保留「`MatMul` 与 `Add` 间无 QDQ + bias 走 `DQ`」的组合：应将 bias 规范化为直接 **FP32 initializer**（`MatMul -> Add(bias FP32) -> Q -> DQ`），或直接将 `MatMul + Add(bias)` 融合为 `Gemm`，并以 `pulsar2 build` 编译通过验证 `AxLoadQDQConfigPass` 对常量输入的配置覆盖。

## 验证

规范化后重新运行 `pulsar2 build --config`（`QuantONNX`、`camelCase` 配置与 tar 校准归档），确认 `AxLoadQDQConfigPass` 与 PPQ 量化阶段通过并继续完成 NPU 编译。

## 相关

[[structure.requant]]、[[structure.pulsar2_config]]、[[structure.fused_patterns]]。
