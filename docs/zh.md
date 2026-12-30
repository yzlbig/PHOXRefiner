# PHOXRefiner 中文说明

[English](../README.md)

PHOXRefiner 从一个参考配体出发，提出局部结构修改方案。程序会检查候选结构，按给定反应条件对候选配体排序，再根据排序结果调整下一轮生成。

## 快速体验

在独立的 Python 3.11 环境中，从仓库根目录运行以下命令。示例使用人工构造的任务，无需显卡、实验数据或模型权重。

```bash
python -m pip install ".[core]"
python -m phoxrefiner demo --out runs/demo
```

## 数据申请

原始实验记录、训练集和评测集均不公开。如有需要，可通过 [GitHub Issue 申请数据访问](https://github.com/yzlbig/PHOXRefiner/issues/new?template=data-access.yml)，简述用途和所需的数据范围。维护者会逐项审核，不保证提供数据。

Issue 内容对所有人可见，请勿填写个人联系方式、粘贴实验记录或上传保密材料。

## 相关文档

[实验复现](workflow.md) · [数据准备](data.md) · [配体排序](rankers.md) · [片段生成](generator.md) · [评测方法](evaluation.md) · [发布说明](release.md)
