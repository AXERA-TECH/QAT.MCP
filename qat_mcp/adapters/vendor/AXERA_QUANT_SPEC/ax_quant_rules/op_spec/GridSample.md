# GridSample

规则定位：`quant-only`

本页是 [ax quant spec](../ax_quant_spec.md) 的逐算子展开。本页与统一规范冲突时，以统一规范为准。

## 规则

- 特征输入必须使用对称 per-tensor S8 或 S16。
- grid 只允许 FP32 或对称 per-tensor S16，不允许 S8 grid。
- FP32 grid 直接输入；静态 FP32 grid 必须是 initializer。
- 运行时 S16 grid 使用完整 Q/DQ；静态 S16 grid 可以使用整数 initializer 经 DQ。
- 输出从通用激活类型中独立选择类型和量化参数，并连接完整 Q/DQ。

本文档未增加限制的属性、shape 和输入形式，遵循模型声明 opset 下的 ONNX 语义。
