# PHOXRefiner 中文复现说明

[英文首页](../README.md) · [数据与划分](data.md) · [评分器](rankers.md) · [生成器](generator.md) · [评测口径](evaluation.md) · [核验记录](verification.md)

## 先在 CPU 上跑通

推荐 Linux 与 Python 3.11。在仓库根目录执行下列命令。Windows 可将第二行替换为 `.venv-core\Scripts\Activate.ps1`。

```bash
python -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -r requirements/core.txt pytest
python -m pip install -e . --no-deps
python -m phoxrefiner demo --out runs/demo
python benchmarks/report.py
python -m pytest -q
```

示例使用人工构造的任务和固定分数，不需要实验数据或模型。输出在 `runs/demo/`。重点检查以下三项。

- `train/pool.jsonl` 保存训练候选。三份反馈文件使用相同的候选，改变权重。
- `test/counts.jsonl` 保留全部三道测试题。合格结构共 3 个，其中 2 个获主评分器判优。只有 1 道题有判优结构。
- `test/phosphorus.jsonl` 包含一个待复核家族的两种构型。它们不进入训练池和主指标。

`benchmarks/report.py` 默认用随包的汇总数复算论文结果。指定 `--runs` 才会汇总新实验。再次执行时请指定新的输出目录，防止覆盖旧结果。

## 完整实验的准备工作

1. 取得单独授权的 4 文件精简数据包或 9 文件原始发布集。仓库不含实测记录、原始生成和权重。仅有原始反应表可复建评分器比较，还需要已有的片段和切割标注才能复建生成任务。
2. 按[首页](../README.md)建立三个独立环境。数据和化学筛选使用 RDKit 2024.09.6，评分器使用 2022.09.5。若从原始反应记录清洗，另用 2026.03.2。不同版本会改变部分结构字符串与编号。
3. 取得 RXNFP Reaction-BERT 和 Chem-R-8B。按[评分器说明](rankers.md)校验并转换前者。按[生成器说明](generator.md)准备后者。原采样后端为 vLLM，单卡可改用 Transformers。
4. 用 `python -m phoxrefiner.workflow --help` 查看参数。缺省只打印命令。使用 `--execute` 才执行。单卡完整示例与分阶段命令见[首页](../README.md)。

| 配置 | 适用范围 |
| --- | --- |
| `--profile main` | 种子 42，训练 D/F，运行配对补全回放、T0 和 Baseline、Risk-Ensemble 三轮对照 |
| `--profile paper` | 两种划分的 D/E/F 多种子对照、OOF、历史回放、四策略及两种主策略的多种子生成、联合复评 |

## 读结果时注意

- 评分器按配体对划分时，同一实验点可出现在其他训练配对中。新结构的泛化看配体家族留出。生成器的测试反应组与生成器训练集隔离，这些组已在主评分器的训练集中出现。
- 每轮测试 624 题，每题生成 16 次。同题内按完整立体结构去重，按 F 的偏好分严格大于 0.5 计数。每题都进分母。模型判优不能直接解释成实测 ee 提高。
- 训练集 P95 阈值实际来自 `target_fragment`。把它换成 `current_fragment` 会改变 R3 的限制。T0 首次建训练池还包含 13,960 条补采，测试集从不补采。
- 论文表 4A 使用分批评分，表 4B 使用合并复评。种子 42 的 T3 Baseline 分别为 720 和 719。对接新硬件时优先比较汇总趋势、任务数和划分指纹。

本包尚未对外发布，代码许可和数据授权分别确认。数据提取命令只生成独立的本地目录。不要把实验目录、数据包或模型目录加入代码仓库。
