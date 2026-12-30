# PHOXRefiner

[中文说明](docs/zh.md)

PHOXRefiner proposes changes to a reference PHOX ligand and ranks the resulting candidates for a given reaction. It checks each structure and uses feedback from the ranking models to guide subsequent edits.

## Quick start

From the repository root, run the demo in a clean Python 3.11 environment. It uses synthetic examples and requires no GPU, experimental data or model weights.

```bash
python -m pip install ".[core]"
python -m phoxrefiner demo --out runs/demo
```

## Data access

We do not publish experimental records or the datasets used for training and evaluation. To [request access](https://github.com/yzlbig/PHOXRefiner/issues/new?template=data-access.yml), briefly describe your intended use and the data you need. The maintainer reviews each request individually. Access is not guaranteed.

GitHub Issues are public. Keep personal details and confidential material out of your request.

## Documentation

[Experiment guide](docs/workflow.md) · [Data preparation](docs/data.md) · [Ligand ranking](docs/rankers.md) · [Fragment generation](docs/generator.md) · [Evaluation](docs/evaluation.md) · [Release notes](docs/release.md)
