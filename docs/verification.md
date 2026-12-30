# Reproduction record

[Archived ranker counts](../benchmarks/ranking.csv) · [Historical replay](../benchmarks/replay.csv) · [Generation counts](../benchmarks/generation.csv)

These checks used existing experiment inputs, saved predictions, and selected checkpoints. They establish which transformations match the recorded runs. These checks did not include full GPU retraining or fresh sampling with the pretrained generator.

| Paper component | Check | Result |
| --- | --- | --- |
| Data | Raw comparison cleaning with the original group assignments | 6,760 rows → 4,967 observations → 6,578 direct comparisons |
| Partitions | Rebuild from the original release and separately from the reduced input schema | All nine file digests verified for each schema. Reduced generator metadata uses its own digests. |
| Ranking | Test decisions from 18 runs across three rankers, two splits and three seeds | The joint contrastive ranker averaged 89.51% on 658 pair-completion comparisons and 72.55% on 980 family-holdout comparisons |
| Inference | CPU inference against archived GPU logits | At seed 42, the pairwise and joint contrastive rankers each changed one of 658 decisions near the threshold. The joint contrastive ranker matched all 980 family-holdout decisions. |
| Risk | Three-fold fit over 5,262 OOF errors | Logistic coefficient differences below 1e−12. All three initial feedback policies matched the 950 saved IDs in order and every weight. |
| Training | Original tokenizer, supervised labels and weights | For the first ensemble-weighted update, all 5,939 training examples and 624 validation examples matched the saved token and label digests. A small CPU LoRA model checked loss and gradient scaling. |
| Initial train generation | Reassemble all 93,784 archived draws | 14,989 assembled, 5,496 strict, 1,668 unique feedback representatives. All representative IDs, fragments, structures and contexts matched. |
| Test chemistry | Baseline after three updates, seed 42, 9,984 archived draws | 2,202 assembled, 1,060 strict and 292 phosphorus review families. The strict set and 584 separate configuration identities matched. |
| Test metrics | Recount 24 evaluations with the joint contrastive and pairwise rankers at seed 42 | Per-task strict and preferred counts agreed with the recorded evaluations. Joint rescoring with the primary ranker was checked separately for 13 sets, including the initial generator output. |
| Retrospective analysis | First selection fraction on stored test logits and measurements | Pair completion at seed 42 selected 375 pairs. Family holdout at matched seeds 42–44 selected 558 per seed. The reported weight shares and mean changes match at table precision. |

## Reading the numbers

Table 4A uses the joint contrastive ranker trained with seed 42 to score each run separately. The table below gives mean preferred candidate counts across generator seeds 42–44.

| Feedback round | Baseline | Ensemble risk weighting |
| --- | ---: | ---: |
| First | 588.67 | 608.00 |
| Second | 620.67 | 629.67 |
| Third | 640.00 | 647.33 |

After three updates, the difference is 7.33 task-level candidates. A paired reaction-group interval includes zero. The means alone do not establish a significant advantage.

Table 4B uses the same ranker to rescore the pooled candidates for generator seed 42. The shared initial generator has 477 preferred candidates. One near-zero candidate changes the baseline count after three updates from **720** in its original batch to **719** in the joint batch. The CSV tracks these in different columns. A blank field means that the corresponding statistic is not supplied. Never transfer the joint 719 into the three-seed mean.

The archived P95 code uses `meta.target_fragment`. The manuscript calls these training reference fragments. Substituting `current_fragment` changes the R3 heavy-atom limit from 14 to 11 and the branch limit from 2 to 1. The other site limits are unchanged. The packaged thresholds follow the experiment.

The original LoRA runs used LLaMA-Factory. The portable trainer uses Transformers and PEFT directly. The initial training pool received additional draws before the first update. Every generator test evaluation uses the same 624 tasks × 16 draws. Hardware, precision, reduction order, tokenization and sampling backend can influence results. Compare the data hashes, task counts, budgets, direction of effects and variation across seeds before investigating small numerical differences.

## Coverage

The paper profile covers the main rankers, generation, feedback arms, retrospective point estimates and paired generation statistics. The CPU baselines and the first-round complexity ablation have separate entry points. The code does not regenerate the manuscript, the additional CheMatE cross-review, all supplementary hypothesis-test families, experimental inventory analyses or wet-lab measurements. Raw measurement cleaning alone cannot recover the curated edit annotations. The full workflow requires separately supplied data and third-party model files.
