> Final results: [FINAL_REPORT.md](FINAL_REPORT.md), including actual pretrained Mixtral and the measured RL extension.

# Pretrained Mixtral 8x7B experiments

Start with [FINAL_REPORT.md](FINAL_REPORT.md), the [compiled paper](results/project-results.pdf), or the [pretrained Mixtral results](results/mixtral/REPORT.md).

All retained model-performance results use the actual Hugging Face `mistralai/Mixtral-8x7B-v0.1` checkpoint. Random-weight model outputs, their derived replay measurements, and the obsolete archive containing them have been deleted.

## Retained results

- `results/mixtral/`: pretrained model identity, exact real-text inputs, 108 core full-model conditions, routing traces, verification metrics, throughput and communication figures, and the actual-model RL integration samples.
- `results/rl/`: six learned scheduling policies trained on Mixtral routing, 24,000 measured training actions, 3,600 held-out replay conditions, policy overhead/regressions, and full-model policy summaries.
- `results/full/`: supporting hardware calibration, controlled synthetic communication, placement, validation, contention ablation, and process-repeat measurements. These 3,492 conditions are network benchmarks; they are not model-throughput results. Their pair cost model is used by the Mixtral/RL schedulers.
- `results/topology.txt` and GPU inventories: hardware provenance.

The original proposal is `research-plan.tex`. The completion audit is [PROJECT_STATUS.md](PROJECT_STATUS.md). Dynamic expert migration and explicit relays remain unimplemented stretch goals. NVLink hardware counters report N/A; achieved payload bandwidth is measured instead.

## Reproduce pretrained model experiments

See [mixtral/README.md](mixtral/README.md) for dependencies, exact checkpoint, inputs, expert-parallel implementation, and timing definitions:

```bash
bin/python experiments/mixtral/download.py
bin/python experiments/mixtral/prepare_data.py
bin/python experiments/mixtral/run.py
bin/python experiments/mixtral/analyze.py
bin/python experiments/mixtral/paper.py
```

See [rl/README.md](rl/README.md) for policy training and held-out evaluation:

```bash
bin/python experiments/rl/run_extension.py
bin/python experiments/rl/analyze.py
```

Launchers use at most four GPUs per job and check device availability. The candidate pool excludes existing GPU 1 work and GPU 0 graphics contexts. Reusing completed files is deliberate; archive the retained data and use fresh output locations for an independent rerun.

## Supporting communication analysis

These commands analyze the retained hardware/synthetic measurements:

```bash
bin/python experiments/core/analyze.py
bin/python experiments/core/analyze_supplement.py
bin/python experiments/core/paper.py
```

`core/run_study.py` and `core/supplement.py` can rerun those networking benchmarks when selected GPUs are free. The old random-model experiment and replay launchers have been removed. Code-only unit tests under `mixtral/test_*.py` remain for runtime validation; their outputs/checkpoints have been deleted and are not experimental model results.

`rl/finalize.py` validates retained experiment counts, regenerates the final reports and paper, and rebuilds `complete-project.tar.gz`. It performs no GPU experiments when all required retained results are complete.
