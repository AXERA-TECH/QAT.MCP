# Concat

规则定位：`量化或原生模式`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 浮点数据模式为 quant-only，所有数据输入和输出都必须具有完整 Q/DQ。
- 所有量化输入的整数量化类型必须相同，`scale` 和 `zero_point` 可以不同。
- 输出的整数量化类型、`scale` 和 `zero_point` 独立于各输入。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。
- 原生整数数据允许使用无 Q/DQ 的原生模式。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
