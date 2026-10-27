# Final project results: DGX-1 topology-aware MoE communication

## Completion and primary findings

The core proposal experiments and the requested bounded RL extension have completed. The project includes actual pretrained Mixtral 8x7B inference; random-weight model results and their derived replays have been deleted. All recorded correctness checks passed. Completed does not mean that the proposed scheduler outperformed NCCL.

Actual pretrained-model performance at 1024 input tokens per GPU (four GPUs; median across five input trials):

| Mapping | Method | Full-model prefill latency ms | Aggregate prompt tokens/s |
|---|---|---|---|
| trained-best | nccl | 449.25 | 9117.5 |
| trained-best | birkhoff | 608.42 | 6732.2 |
| trained-best | topology | 525.62 | 7792.7 |
| trained-default | nccl | 547.76 | 7477.8 |
| trained-default | birkhoff | 740.15 | 5534.0 |
| trained-default | topology | 693.12 | 5909.5 |

Actual cached autoregressive decoding (128-token prompts, 32 incremental calls; median across three trials):

| Mapping | Method | Aggregate generated tokens/s |
|---|---|---|
| trained-best | nccl | 33.3 |
| trained-best | birkhoff | 21.0 |
| trained-best | topology | 20.4 |
| trained-default | nccl | 35.6 |
| trained-default | birkhoff | 22.7 |
| trained-default | topology | 21.3 |

Prompt tokens/s and generated tokens/s are different metrics. Topology-aware staging must be judged against NCCL at the same mapping; placement must be judged using the same method. The data retain scheduler regressions rather than treating model prediction accuracy or lower modeled cost as speed.

## RL extension

Six small actor-critic scheduling policies (three seeds, history/static variants) were trained for 24,000 real measured GPU communication actions in total, on routing from disjoint pretrained-model text inputs. They select among NCCL, Birkhoff, and topology-aware execution; they do not train Mixtral weights. Frozen policies were tested on 400 held-out matrices across two placements, producing 3,600 verified method/matrix conditions. A predeclared seed was then deployed in actual full pretrained-model inference for 36 additional timing conditions.

| Mapping | Policy | Benefit vs fixed NCCL | Benefit vs topology heuristic | Regressions >5% vs NCCL |
|---|---|---|---|---|
| best | rl_history_11 | 0.415x | 1.483x | 100.0% |
| best | rl_history_23 | 0.416x | 1.486x | 100.0% |
| best | rl_history_47 | 0.416x | 1.485x | 100.0% |
| best | rl_static_11 | 0.504x | 1.800x | 100.0% |
| best | rl_static_23 | 0.497x | 1.777x | 100.0% |
| best | rl_static_47 | 0.498x | 1.780x | 100.0% |
| default | rl_history_11 | 0.452x | 1.435x | 100.0% |
| default | rl_history_23 | 0.459x | 1.460x | 100.0% |
| default | rl_history_47 | 0.458x | 1.455x | 100.0% |
| default | rl_static_11 | 0.535x | 1.701x | 100.0% |
| default | rl_static_23 | 0.535x | 1.700x | 100.0% |
| default | rl_static_47 | 0.542x | 1.724x | 100.0% |

Ratios above one favor the learned policy. The RL report includes training wall time, action fractions, decision overhead, the static-history ablation, and both improvements and regressions.

| Full pretrained deployment | Prompt tokens/GPU | Method | Aggregate tokens/s |
|---|---|---|---|
| prefill | 1024 | nccl | 9108.8 |
| prefill | 1024 | rl_history | 8506.3 |
| prefill | 1024 | rl_static | 8708.9 |
| decode | 128 | nccl | 39.2 |
| decode | 128 | rl_history | 23.8 |
| decode | 128 | rl_static | 27.4 |

## Evidence and artifacts

- [Pretrained Mixtral results](results/mixtral/REPORT.md): 108 actual full-model conditions, raw samples, real trained routing, independent HF layer checks, throughput and communication figures.
- [RL results](results/rl/REPORT.md): training and held-out evaluation, source/checkpoints, and actual-model policy deployment.
- [Standalone communication study](results/full/REPORT.md): 3,492 supporting calibration, synthetic communication, validation, ablation, and process-repeat conditions. These are networking benchmarks, not model throughput results.
- [Proposal completion audit](PROJECT_STATUS.md) and [original proposal](research-plan.tex).
- [Combined editable paper](results/project-results.tex) and [compiled PDF](results/project-results.pdf).
- [Reproduction instructions](mixtral/README.md) and [RL instructions](rl/README.md).

## Scope and limits

The candidate pool is GPUs 2–7; existing work on GPU 1 and GPU 0 graphics were excluded. All jobs use at most four GPUs. Synthetic communication tests cover three and four ranks; full-precision pretrained-model tests use four. Placement search covers all 120/360 feasible model-scored mappings within that six-GPU pool, while only selected mappings are empirically tested. A modeled optimum is not an empirical runtime oracle.

NVLink hardware throughput counters were queried and return N/A; achieved per-pair/aggregate payload bandwidth is provided instead. Shared-host activity is not isolated, and input trials within jobs do not establish independent-day reproducibility. This is a custom reference PyTorch expert-parallel runtime, not an optimized serving-engine ceiling. The actual checkpoint, all trained experts, original top-2 routing, and real text inputs are used. No Mixtral training or fine-tuning is claimed.

Dynamic expert migration and explicit multi-hop relays were designated stretch goals in the proposal and are not implemented. The optional RL extension requested by the user is implemented and measured. No claim is made that all possible topology-aware schedulers or learned policies behave like this implementation.

## Completed follow-up experiments

The [follow-up report](results/followup/SUMMARY.md) adds 342 verified actual pretrained-model conditions, 2,592 trained-route communication replay conditions, and 602 exact transport checks. It covers endpoint overlap, schedule reuse, larger batches, static capacity-aware expert placement under contention, routing-metadata gathering, and alternating ABBA placement repeats. The selected placement benefit persists; custom schedulers do not outperform same-placement NCCL overall. The combined editable LaTeX and PDF now integrate these follow-ups with the original study.
