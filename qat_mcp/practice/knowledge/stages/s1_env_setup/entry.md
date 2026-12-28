---
id: stages.s1_env_setup.entry
title: AXERA S1 环境与工具链入场
version: 1
stages: [s1_env_setup]
checkpoints: [s1.env_probe, s1.env_deps, s1.env, s1.toolchain, s1.convert_toolchain]
---

## 判断顺序

核对解释器路径、Python ABI、CUDA 驱动和依赖版本。训练环境的 PyTorch 2.6.0 CUDA 构建应符合驱动探测结果，AXNN 9.0 编译环境使用 CPython 3.13。按 Project pin 校验本地源码、Pulsar2 版本及哈希。结合目标 opset 核对 PyTorch 导出器、ONNX 和 ONNX Runtime 的兼容性。

## 验证

用同一个 workspace 的解释器重跑环境和工具链检查，确认 GPU 张量运算通过。

## 相关

[[stages.s1_env_setup.environment_mismatch]]、[[stages.s1_env_setup.toolchain_pin]]。

拆分自 `practices.qat-axera.environment_setup`。
