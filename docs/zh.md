# PHOXRefiner

**面向特定反应的 PHOX 配体优化** · [English](../README.md)

给定一个参考配体和一组反应条件，哪些局部改动值得进一步实验？PHOXRefiner 保留配体骨架，尝试替换指定位点的取代基，再将每个候选配体与参考配体在相同反应条件下进行比较。

![PHOX 配体的局部替换示例，青色标出参考配体的甲基和三个候选结构中的乙基、异丙基与正丙基。](ligand-edits.svg)

*图中展示了示例程序里的三种改法。青色部分从甲基分别换成乙基、异丙基和正丙基，其余结构保持不变。*

## 工作原理

1. **生成片段。** [片段生成模型](generator.md)为指定位点提出替换方案。
2. **筛选结构。** [筛选程序](evaluation.md)将片段组装成完整配体，检查立体化学，剔除重复或与原结构相同的候选。
3. **比较配体。** [排序模型](rankers.md)根据反应条件，预测候选配体与参考配体中哪一个更有潜力。
4. **利用反馈。** 从训练任务中选出有价值的修改方案，根据排序结果的不确定性调整样本权重，用于下一轮训练。

## 快速体验

在独立的 Python 3.11 环境中，从仓库根目录运行以下命令。示例采用人工构造的任务和预设分数，只需 CPU，无需下载实验数据或模型权重。

```bash
python -m pip install ".[core]"
python -m phoxrefiner demo --out runs/demo
```

### 如何看结果

这个示例展示了**候选数量**和**任务覆盖率**的区别。上图的 3 个候选配体中，有 2 个在模拟评分中排在参考配体之前。由于它们来自同一个任务，3 个任务中只有 1 个找到了排名更高的候选。

| `runs/demo/` 下的文件 | 可以查看的内容 |
| --- | --- |
| `test/candidates.jsonl` | 图中参考配体右侧的三个候选结构 |
| `test/counts.jsonl` | 每个任务的候选数量，包括没有候选通过筛选的任务 |
| `metrics.json` | 整体统计结果和训练样本权重 |

## 复现研究结果

运行 `python benchmarks/report.py` 可根据仓库中的[汇总结果](../benchmarks/)复算论文中的统计指标。完整流程见[实验指南](workflow.md)、[数据准备](data.md)和[复现记录](verification.md)。

## 研究数据

如需复现论文结果或开展相关研究，欢迎通过 [GitHub Issues](https://github.com/yzlbig/PHOXRefiner/issues/new?template=data-access.yml) 与我们交流数据需求。
