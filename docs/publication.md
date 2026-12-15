# 公开仓库与复现范围

FusionVC 比较 H1 hESC 单基因扰动预测中的基线、冻结编码器、三种融合、MMD 和知识蒸馏。[测试结果](../results/final-test/README.md)来自固定版本评测工具的本地运行。完整测试表达已用于评分。

## 可直接查阅的内容

仓库保留源代码、配置、测试、依赖说明、分数、图表、抽样计划与来源记录。原始数据、第三方模型权重、完整训练检查点、Student 推理包、表达缓存、外部代码快照、论文 PDF 和运行环境需另行准备。详见[资源说明](resources-and-data.md)和[复现步骤](reproduce.md)。

[发布清单](../PUBLICATION_MANIFEST.json)记录仓库文件的字节数与 SHA-256，不包含清单本身。核对时以 Git 存储的原始字节为准，自动转换换行会改变本地文件摘要。早期实验记录的路径和版本号用于说明历史运行环境。

## 结果与限制

八组神经模型的平均绝对误差均未低于无扰动对照。蒸馏改善该指标的同时降低了差异表达恢复分数。内部核验仅覆盖记录中列出的环境和产物。最新自动检查见 [GitHub Actions](https://github.com/xifengke/FusionVC/actions)。

## 引用与许可

[项目引用](../CITATION.md) · [项目自有代码的 MIT 许可](../LICENSE) · [第三方来源与条款](../THIRD_PARTY.md)
