---
# 必填：将 <family> 替换为模型族小写标识（并在 tags.yaml 的 practices 中注册）
id: practices.<family>.entry
title: <模型族名称> PT2E QAT 与 AXERA NPU 交付经验
version: 1

stages:
  - s2_baseline_validation
  - s3_prepare_ptq
  - s4_structure_smoke
  - s5_qat
  - s6_export_final
  - s7_evaluate
checkpoints:
  - s2.model_structure
  - s2.knowledge_route
  - s3.graph_import
  - s3.graph_alignment
  - s4.structure
  - s4.structure_recheck
  - s5.knowledge_route
  - s5.qat_eval
  - s6.structure
  - s7.sim_result
  - s7.board_result

# 项目在 project.toml 中配置 [model].practice_tags = ["<family>"] 即可自动命中
practice_tags:
  - <family>
structure_tags:
  - graph-tracing
  - quantization-domain

# 可选：S5 训练参数建议（键须来自 training-config.yaml 或项目扩展键；Profile 显式配置优先）
# suggested_parameters:
#   optimizer: adamw
#   observer_frozen: false
#   lr_scheduler: linear

# 可选：S2 量化范围建议
# qat_scope:
#   include_modules: [backbone, neck, head]
#   exclude_modules: [postprocess]
#   exclude_roles: [postprocess]
#   forward_change: false
---

## 现象

概述该模型族（覆盖的具体变体/任务）在 AXERA NPU 上进行 PT2E QAT 与部署时最常见的问题与典型特征。

## 成因

列出该模型族架构特点带来的核心量化/构图难点（如特定算子、动态 shape、头部分支、多尺度融合或训练 Loss 特性）。

## 判断顺序

1. **S2 基线与结构**：部署边界划分（Host vs NPU Core）、输入尺寸/动态维度约束、多任务输出契约。
2. **S3 构图与量化域**：PT2E 构图对齐自检项、敏感层/Attention/Head 的推荐位宽与对称性配置。
3. **S5 训练与归因**：与 FP32 训练配方的差异（优化器、学习率、数据增强、EMA/BN 冻结策略）与精度掉点排查顺序。

## 修复

### 1. 模型结构与 PT2E 构图（S2–S3）
- 列出必须的结构改造或构图补丁（说明权重 `strict=True` 兼容要求）。

### 2. 量化域与分档配置（S3–S4）
- 给出 `accuracy` / `balanced` / `throughput` 等档位的推荐量化策略（提示 regional FX 节点需按拓扑动态发现，禁止硬编码跨模型复用）。

### 3. S5 训练与 S6/S7 交付（S5–S7）
- 训练配方注意点、选优口径、QuantONNX/Pulsar2 配置生成及板端验收注意事项。

## 验证

1. S2：FP32 基线与原仓库同口径对齐，结构改造后 `s2.weight_load` 与 `s2.equivalence` 通过。
2. S4/S6：QuantONNX 通过 ONNX checker、ORT 推理、结构检查与 Pulsar2 编译。
3. S5/S7：记录代表性变体的 FP32 vs QAT vs QuantONNX vs AXModel 精度与性能参考基线。

## 相关

- [[structure.graph_tracing]]
- [[structure.requant]]
- [[structure.quant_spec]]
