# Project completion audit

The proposal is `research-plan.tex`. All retained model-performance results use actual pretrained Mixtral. Random-weight model results and derived replays have been deleted.

| Proposal requirement | Evidence | Status |
|---|---|---|
| DGX topology and pair calibration | `results/full/topology` is represented by `results/topology.txt`; three `results/full/calibration-*.json` files, 297 conditions, 30 directed pairs in available GPU pool 2–7, six sizes and selected concurrency | Complete |
| Three/four GPU budget | All launchers use at most four GPUs; synthetic core tests cover three and four ranks | Complete |
| Static placement | `results/full/placements.json`: 120/360 injective model-scored mappings, default/greedy/exhaustive choices, tested selected placements | Complete within available six-GPU pool |
| Default NCCL, FAST-inspired, topology-aware scheduling | `core/scheduling.py`, `results/full/evaluation-*.json`: 1,890 main verified conditions; stage conservation tests | Complete |
| Balanced, skewed, hotspot, Zipf and changing traffic | Six synthetic patterns, multiple sizes, five seeds; actual pretrained routing and RL replay below | Complete |
| Placement and scheduling separated | NCCL-only placement comparisons and same-mapping scheduler comparisons in `results/full/REPORT.md` | Complete |
| Scheduling overhead, completion time, effective bandwidth | Raw samples, dynamic-call/decision timing, CSV summaries; `results/mixtral/layer-communication.csv` adds real routing bytes and phase times | Complete |
| Per-link/per-pair measurement | Pair achieved bandwidth measured; NVLink hardware throughput probe returns N/A (`results/mixtral/nvlink-counter-probe.txt`) | Measured pair bandwidth; hardware counters unavailable |
| Recorded real MoE routing | Actual pretrained Mixtral 8x7B, all 32 layers, original trained top-2 router, WikiText inputs, `results/mixtral/trained-*.json` | Complete |
| Actual pretrained-model end-to-end inference | Both default and selected four-GPU mappings; 108 conditions including 128/512/1024-token prefill and cached autoregressive decoding; independent pretrained layer/output checks | Complete |
| Validation, ablations, repeated runs | Held-out size validation, contention ablations, fresh-process synthetic repeats, five prefill input trials and three decode trials | Complete; not independent-day replication |
| RL training after core completion | Three seeds, history/static variants, two training placements; disjoint trained-model trace inputs | Complete |
| RL held-out evaluation and overhead/regression report | Frozen-policy actual GPU trace replay on both placements, plus full pretrained-model integration with predeclared seed | Complete |
| Figures, editable report, raw artifacts | Synthetic report exists; pretrained report and PDF exist; unified final/RL reports follow final audit | Complete |
| Dynamic expert migration, explicit multi-hop relays | Proposal explicitly labels these stretch goals | Not required; not implemented |

The RL extension is detached from the chat session (`nohup setsid`) and writes `results/rl/extension.log`. Core results are saved and verified. Completion must not be reported for RL until both held-out result files and the actual full-model policy result are complete and validated.

Limits: candidate GPUs exclude occupied GPU 1 and GPU 0 graphics contexts; shared-host activity is not isolated. The model-scored placement optimum is not an empirical runtime oracle. The runtime is custom PyTorch expert parallelism, not a tuned serving engine. Hardware link counters report N/A, so achieved payload bandwidth must not be relabeled as hardware utilization. Full-precision pretrained inference is four-GPU; three-GPU results are standalone communication results. RL trains a scheduling policy, not Mixtral weights.

Final audit passed: both core pretrained runs, all six trained policies on both placements, both held-out replay jobs, and full pretrained policy inference are complete. See FINAL_REPORT.md.
