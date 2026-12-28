# InstanceNormalization

规则定位：`quant-only`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 数据输入和输出都必须具有完整 Q/DQ，二者的量化参数相互独立。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。
- 存在的 affine scale 和 bias 必须是直接使用的 FP32 initializer，不量化。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
