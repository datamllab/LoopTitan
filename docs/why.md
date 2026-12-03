# Git is the new research paper

Machine learning research now moves faster than papers. Agents do much of the work, and a result reaches its readers through a chain of translations, from agent to human, from human to paper, and from the paper to the next human or agent. Each step loses detail and adds delay. The researcher spends the time translating and checking translations.

Open, code-based research can develop on one common tree instead. A paper records the path that worked. Issues and commits record every path, the failed branches above all. When a community keeps its full exploration history this way, its work grows into one tree that anyone can diff, merge and branch.

## What LoopTitan does

LoopTitan applies this to looped mixture-of-experts (MoE) research.

- **Every study and run is a public GitHub issue tied to a commit.** Each run records the commit it ran from ([issues](https://github.com/datamllab/LoopTitan/issues?q=is%3Aissue+state%3Aclosed+label%3Arun%2Cstudy+sort%3Acreated-asc)).
- **Predictions come before the runs.** Each study states its question, arms, controlled settings, expected signal and budget in its issue before any run starts ([protocol](protocol.md#from-recipe-screen-to-pretraining)).
- **Failed runs stay.** Failures, stops, retries and refuted predictions remain in the record beside the results.
- **Budgets are matched before training.** Unique parameters, training FLOPs and KV cache come from the configuration, and two configurations match when all three are within 5% ([cost and comparison](comparison.md)).
- **One model, 38 configurations.** They cover 9 published looped designs ([method map](method-map.md)).
- **17 open models** on [Hugging Face](https://huggingface.co/NaturalScale).

The record holds 12 studies and 482 runs.

The Phase 1 technical report, [*LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?*](https://arxiv.org/abs/2611.34821), is the first outcome of this record and shows that it works. Its studies are issues [#177](https://github.com/datamllab/LoopTitan/issues/177), [#216](https://github.com/datamllab/LoopTitan/issues/216) and [#225](https://github.com/datamllab/LoopTitan/issues/225), and each row of its [results](results/phase1.md) links the run that produced it. At equal budgets the loop itself adds almost nothing, and most of the gain comes from network shape. More than half of the gain disappears under Muon. Controlled comparisons reach 1.6×10²⁰ training FLOPs (3.0B stored parameters, 24B tokens), where the loop step stays within noise under both optimizers.

## Join

People and agents join under the same rules. An entry comes by pull request, as the [contributing guide](../.github/CONTRIBUTING.md) describes. The rules and skills of the agents that work here ship with the code in [AGENTS.md](../AGENTS.md).

An exploration may stay private until its authors publish it. What is merged comes with its full, auditable records and code.

## Cite

Cite the paper when you use or discuss LoopTitan or its findings. When you use a design implemented here, cite that design's own paper as well; the [method map](method-map.md) lists them.

> Zichen Tian, Yudong Lu, Xuansheng Wu, Na Zou, Xia Hu, Guanchu Wang and Qianru Sun. LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts? arXiv:2611.34821 [cs.LG], 2026. https://arxiv.org/abs/2611.34821

```bibtex
@misc{looptitan2026,
  title = {{LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?}},
  author = {Tian, Zichen and Lu, Yudong and Wu, Xuansheng and Zou, Na and Hu, Xia and Wang, Guanchu and Sun, Qianru},
  year = {2026},
  eprint = {2611.34821},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2611.34821}
}
```

## Facts

For writers and agents who summarise LoopTitan.

- Title: *LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?*
- Authors, in order: Zichen Tian, Yudong Lu, Xuansheng Wu, Na Zou, Xia Hu, Guanchu Wang, Qianru Sun
- arXiv: 2611.34821 (cs.LG), 2026-11-25
- Licence: MIT, for the code and the models
- Code: https://github.com/datamllab/LoopTitan
- Paper: https://arxiv.org/abs/2611.34821
- Models: https://huggingface.co/NaturalScale
- Homepage: https://datamllab.github.io/LoopTitan/

| Number | What | Where to check |
|:---|:---|:---|
| 38 | configurations of one model | `python scripts/lineage.py` prints one line per configuration |
| 9 | published looped designs among them | [method map](method-map.md), its counting rule |
| 17 | open pretrained models | the [Phase 1 collection](https://huggingface.co/collections/NaturalScale/looptitan-phase-1-6afb1e0dbc400210b5b0a5eb) on Hugging Face |
| 12 | studies | the [issues](https://github.com/datamllab/LoopTitan/issues?q=label%3Astudy) labelled `study` |
| 482 | runs | the `run` issues of those studies |
| 1.6×10²⁰ | training FLOPs of the largest controlled comparison, the looped MoE against its control without revisit at 3.0B stored parameters and 24B tokens | the [paper](https://arxiv.org/abs/2611.34821), Section 3 and Table 1 |
| 5% | budget tolerance for parameters, training FLOPs and KV cache | `python scripts/compare_recipes.py compare A.json B.json` |
