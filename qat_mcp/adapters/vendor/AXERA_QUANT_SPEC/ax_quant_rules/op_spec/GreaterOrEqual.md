# GreaterOrEqual

规则定位：`non-quant-only`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 算子自身不拥有输入或输出 Q/DQ。
- 算子可以位于含 Q/DQ 模型的非量化子图中，也可以消费上游 DQ 产生的 FP32 或原生类型数据。
- 算子的输入、输出和辅助参数使用 ONNX 原生类型语义。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
