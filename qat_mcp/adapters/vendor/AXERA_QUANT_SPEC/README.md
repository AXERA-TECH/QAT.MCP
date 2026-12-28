# AXERA QUANT SPEC

本仓库为 AXERA QUANT SPEC 的说明文档，提供了文档说明以及检测 quant_onnx 是否符合规范的工具。

文档链接: https://axera-tech.github.io/AXERA_QUANT_SPEC

检测工具使用方法:

```bash
pip install -r requirements.txt
python src/verify_qat_onnx.py -m quant_onnx.onnx -c
```

## 开源引用

本项目引用或依赖以下开源项目：

| 项目 | 仓库 | 许可证 | 用途 |
| ---- | ---- | ------ | ---- |
| Netron | <https://github.com/lutzroeder/netron> | MIT | 模型图可视化；`docs/netron/` 内嵌其浏览器端静态资源，本地服务同时复用其 Python 后端 |
| ONNX | <https://github.com/onnx/onnx> | Apache-2.0 | ONNX/QDQ 模型解析、结构校验与 shape 推断；规则体系基于 ONNX 算子语义 |
| Rich | <https://github.com/Textualize/rich> | MIT | verifier 命令行报告的表格渲染 |
