# Div

规则定位：`quant-only`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 两个浮点数据输入和输出都必须具有完整 Q/DQ。
- 两个输入与输出的整数量化类型、`scale` 和 `zero_point` 相互独立。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
