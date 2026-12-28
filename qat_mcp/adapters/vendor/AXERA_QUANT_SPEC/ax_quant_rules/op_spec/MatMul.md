# MatMul

规则定位：`quant-only`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 两个输入都必须使用对称 per-tensor S8 或 S16。
- 两个输入的整数量化类型必须相同；`scale` 和 `zero_point` 可以不同。
- 输出从通用激活类型中独立选择类型和量化参数，并连接完整 Q/DQ。
- 静态量化输入可以使用 FP32 initializer 经 Q/DQ，或整数 initializer 经 DQ。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
