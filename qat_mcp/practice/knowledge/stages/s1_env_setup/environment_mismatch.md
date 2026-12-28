---
id: stages.s1_env_setup.environment_mismatch
title: S1 解释器与训练依赖不匹配
version: 1
stages: [s1_env_setup]
checkpoints: [s1.env_probe, s1.env_deps, s1.env]
findings: [s1_env_declared_deps_mismatch, s1_env_python_mismatch, s1_env_torch_mismatch, s1_env_variant_mismatch]
---

## 现象

环境探测的 Python、PyTorch 版本或 CUDA 构建与 Project 声明不符，或已安装依赖无法导入。

## 成因

Job 可能使用了错误的解释器，也可能安装了与驱动不兼容的 PyTorch 构建或不同 ABI 的 wheel。

## 判断顺序

先对照 Job 实际解释器、workspace 环境前缀与目标机驱动，再核对导入失败包及其版本。

## 修复

按 S1 的依赖契约修正对应环境的路径或包版本。

## 验证

用同一解释器重跑 S1 环境检查及 CUDA 张量运算，记录实际导入的包版本。

## 相关

AXERA 阶段设计 §3.5。

拆分自 `practices.qat-axera.environment_setup`。
