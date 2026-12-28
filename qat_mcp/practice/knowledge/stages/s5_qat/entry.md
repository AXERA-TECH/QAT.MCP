---
id: stages.s5_qat.entry
title: AXERA S5 正式 QAT 入场
version: 1
stages: [s5_qat]
subflows: [s5.knowledge_route]
checkpoints: [s5.knowledge_route]
training_defaults:
  seed: 0
  optimizer: sgd
  lr: 2.0e-5
  weight_decay: 0.0005
  lr_scheduler: linear
  batch: 64
  epochs: 50
  early_stop_patience: null
  augment: false
  observer_frozen: true
  dropout_frozen: true
  qat_validate: true
---

## 判断顺序

核对 S3 冻结的量化配置和 PTQ `warm_start` 选出的初始化权重。使用 S2 登记的完整训练划分和验证协议。沿用项目的权重保存频率，每个候选在完整验证集上打分，同指标优先较早的 epoch 或 step。用登记后的 `best.pt` 和同一量化配置复评。学习率、batch、增强和轮次按项目训练配置确定。

`training_defaults` 中的 `sgd`、`lr=2.0e-5` 和 `observer_frozen=true` 源自视觉/CNN 基准经验，**不保证对所有模型架构通用**（例如 Transformer、时频/音频分离、含 GroupNorm/LayerNorm 的网络在早期冻结 observer 或使用 SGD 时可能严重掉点）。非 CNN 模型族应在 `practices/<family>/` 的 `suggested_parameters` 或项目 `[profile.training_config]` 中显式覆盖 `optimizer`（如 `adamw`）、`observer_frozen`（`false` 或配合 `observer_freeze_epoch` 延迟冻结）及 `lr`。`epochs` 是上限，实际停止时机由训练策略决定。

核心配置键为 `batch`（注意不要误写为 `batch_size` 扩展键）。受显存或静态部署图约束时，项目可通过梯度累积（静态 `micro_batch=1`）或动态 batch 真前向（`export_for_training` 配合 `example batch >= 2` 与 `Dim("B", min=1, max=max_batch)`）落实 `batch > 1`，不得静默退化为单步 `batch=1`，且训练产出的 `best.pt` 必须能 `strict=True` 加载回静态推理/部署图。

## 验证

核对训练和评估的样本覆盖、选优记录与 `best.pt` 哈希，确认复评引用当前 S3 量化配置。

## 相关

[[stages.s5_qat.training_failure]]、[[stages.s5_qat.best_selection]]、[[stages.s5_qat.metric_drop]]、[[stages.s5_qat.accuracy_tuning]]。AXERA 阶段设计 §7。

拆分自 `practices.qat-axera.formal_training`。
