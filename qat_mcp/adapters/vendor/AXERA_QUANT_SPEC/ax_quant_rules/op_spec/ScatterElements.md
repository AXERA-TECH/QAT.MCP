# ScatterElements

规则定位：`quant-only`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- data 和 updates 都必须量化，并且整数量化类型相同；二者的 `scale` 和 `zero_point` 可以不同。
- 输出独立选择激活量化类型和参数，并连接完整 Q/DQ。
- 激活量化类型从 S8 对称或非对称、U8 非对称、S16 对称、U16 非对称中选择，粒度为 per-tensor。
- indices 使用原生整数类型，不量化。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
