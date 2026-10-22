# DGX-1 topology-aware MoE communication study

## Measured speed and throughput

These supporting experiments measure communication completion time. Pretrained Mixtral tokens/s is reported separately in ../mixtral/REPORT.md. Model prediction errors later in this report are supporting diagnostics, not performance gains.

- Placement: the selected three-rank mapping gave 1.997x NCCL communication speedup over the default; four-rank heuristic and exhaustive mappings gave 2.378x and 2.327x. These are geometric means across all tested patterns, payload sizes, and traffic seeds on this shared-machine run.
- Scheduling: topology staging was slower than NCCL in aggregate at every tested mapping after metadata, planning, and communication were included. It improved over uniform Birkhoff staging by 1.13–1.17x on three-rank mappings; four-rank results were mixed.

Example measured dynamic-call latency at 16 MiB per source, balanced traffic (median of five condition medians; lower is faster):

| Ranks | Placement | NCCL ms | Birkhoff ms | Topology ms |
|---|---|---|---|---|
| 3 | default | 4.138 | 4.555 | 4.326 |
| 3 | heuristic | 1.568 | 3.504 | 2.988 |
| 4 | default | 2.502 | 3.988 | 4.675 |
| 4 | exhaustive | 0.624 | 1.639 | 2.161 |
## Scope and environment

This run implements the proposal’s core standalone communication study. Six initially idle GPUs (2–7) formed the candidate pool. Each job used three or four GPUs, sequentially. GPU 1 was already occupied and GPU 0 hosted graphics contexts, so neither was included. The mapping search therefore covered P(6,3)=120 and P(6,4)=360 mappings rather than P(8,4). Results are conditional on this pool and shared-host activity.

PyTorch/NCCL versions are embedded in each raw JSON and dependencies are frozen in requirements-lock.txt. NCCL_IB_DISABLE=1 was set for all full-study jobs after the default transport hit an InfiniBand local protection error; the failed log is retained. Conclusions concern this transport configuration.

## Methods

Calibration measured six message sizes (1 KiB–16 MiB), all 30 directed pairs, and selected concurrent full one-to-one permutations. Three four-GPU calibration jobs produced 297 conditions, with 20 timed repetitions following four warmups. Pair costs are nonnegative linear latency/byte fits. Concurrency inflation is the median measured/predicted ratio for a calibrated physical edge set, floored at one. Unseen edge sets use one. The model omits detailed shared-route topology and size-dependent contention.

The NCCL baseline uses variable split all_to_all_single. The FAST-inspired baseline pads remote integer demand to equal row/column totals and decomposes it into Birkhoff matchings, transmitting real bytes only. It is not a reproduction of FAST’s complete two-tier implementation. The proposed heuristic greedily packs full edges using predicted pair durations and measured concurrent-stage inflation, then selects the lower-model-cost candidate between that schedule and Birkhoff. It preserves direct endpoint transfers and uses no relays.

All staged methods use a charged global barrier between stages, including idle ranks, to enforce the stage semantics. This Python implementation and the extra NCCL launches/fences impose material overhead. NCCL is allowed its own internal communication strategy. A separate dynamic-path measurement includes traffic-row all_gather, CPU materialization, planning, and execution for every method. The communication-only measurement precomputes stages. Decision time is also recorded. Preallocated payload buffer setup is excluded for all methods.

Placement minimizes the sum of fitted directed costs on the average of six synthetic patterns and ten training seeds (0–9). The heuristic greedily maps the most communicating ranks. This follows the NVTAGS placement principle but is not NVTAGS. The exhaustive placement is optimal for this surrogate objective only, not an empirical runtime oracle. Test seeds 1000–1004 are disjoint from placement seeds.

Evaluation randomizes the order of method/pattern/size/seed conditions within each process group. Six patterns are balanced, 4x and 16x destination hotspots, Zipf exponent 1.5 with source-specific shuffled preferences, exponential random skew, and sparse cyclic traffic. Total source volume is fixed, includes self traffic, and spans 16 KiB, 1 MiB, 16 MiB. Source identity/destination payloads are checked for every condition. Each of five traffic seeds has 20 timed communication samples and 10 dynamic samples after warmup. Maximum rank completion is reduced after timing; host dispatch and synchronization are included.

## Results

1890 evaluated conditions were saved; all verified: True. Raw samples are in evaluation-*.json. Tables: measurements.csv and speedups.csv.

| Ranks | Placement | Physical mapping | NCCL geomean speedup vs default |
|---|---|---|---|
| 3 | default | [2, 3, 4] | 1.000x |
| 3 | heuristic | [7, 6, 4] | 1.997x |
| 3 | worst | [2, 4, 5] | 1.079x |
| 4 | default | [2, 3, 4, 5] | 1.000x |
| 4 | exhaustive | [4, 7, 6, 5] | 2.327x |
| 4 | heuristic | [4, 7, 5, 6] | 2.378x |
| 4 | worst | [2, 5, 3, 4] | 1.023x |

Placement aggregate weights each pattern/size/seed equally; speedups below one are regressions. It does not establish that the modeled optimum is the runtime optimum.

| Ranks | Placement | Topology / NCCL benefit, dynamic path | Topology / Birkhoff benefit, dynamic path | Median topology decision time |
|---|---|---|---|---|
| 3 | default | 0.601x | 1.132x | 139.9 us |
| 3 | heuristic | 0.443x | 1.174x | 138.7 us |
| 3 | worst | 0.582x | 1.154x | 130.7 us |
| 4 | default | 0.342x | 0.940x | 680.5 us |
| 4 | exhaustive | 0.293x | 1.031x | 593.2 us |
| 4 | heuristic | 0.290x | 1.033x | 596.7 us |
| 4 | worst | 0.328x | 0.870x | 736.8 us |

A benefit ratio above one means topology scheduling is faster. The aggregate ratios above weight each pattern/size/seed equally. Per-condition 95% percentile bootstrap intervals in speedups.csv resample five matched traffic-seed ratios (3,000 draws). These characterize variation across the sampled seeds within a process group; they are not independent-job or across-day confidence intervals. No multiple-comparison correction or significance claim is made.

![Pair bandwidth](pair-bandwidth.png)

![Dynamic scheduling comparison](scheduling-speedup.png)

## Interpretation and limits

A completed core study does not require the proposed heuristic to outperform NCCL. Assess its benefit using the measured dynamic path, not just fitted schedule costs or precomputed execution. If staging loses, this implementation does not support a speedup claim. Separating a better scheduler from Python overhead would require a lower-level implementation and another experiment.

The fitted calibration data are in-sample; an additional held-out-size validation is reported below. Selected mappings are empirically tested, not every candidate mapping. Timing on a shared machine does not measure per-link utilization, reserve the fabric, or isolate background activity. Aggregate remote bytes/time can be derived from measurements.csv; it is not physical link bandwidth. No claim of V100 peak bandwidth or complete hardware saturation is made.

The learned-policy extension is reported separately in ../rl/REPORT.md using actual pretrained Mixtral routing. Dynamic expert migration and multi-hop forwarding remain stretch goals and are not implemented.

## References

- FAST source consulted for the decomposition principle: https://arxiv.org/html/2505.09764v2
- PyTorch communication API: https://docs.pytorch.org/docs/stable/distributed.html

## Held-out cost-model validation

- pair: 36 held-out conditions, median absolute relative prediction error 5.6%, mean 8.0%.
- concurrent: 9 held-out conditions, median absolute relative prediction error 10.8%, mean 11.0%.

These use held-out 32 KiB, 2 MiB, and 8 MiB pair messages and 2 MiB concurrent messages on GPUs 2,3,4,5. They were not refitted into the model and cover a subset of pairs.

## Contention ablation and fresh-process repeat

| Ranks | Comparison | Geomean dynamic-path speedup |
|---|---|---|
| 3 | With contention / without contention benefit | 0.995x |
| 3 | Topology / NCCL benefit, default mapping, original | 0.601x |
| 3 | Topology / NCCL benefit, default mapping, fresh process | 0.581x |
| 4 | With contention / without contention benefit | 1.001x |
| 4 | Topology / NCCL benefit, default mapping, original | 0.342x |
| 4 | Topology / NCCL benefit, default mapping, fresh process | 0.336x |

Ratios above one favor the named proposed variant. Ablation conditions used the same randomized-order, five-seed design as the main sweep and four methods. The fresh-process repeats use the same default mappings and test seeds in a new process group; two jobs are insufficient for across-day confidence intervals.
