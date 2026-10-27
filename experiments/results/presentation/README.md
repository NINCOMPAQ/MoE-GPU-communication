# Figures for project discussion

[Download the three-page PDF](professor-results.pdf). Each figure also has PNG (slides), PDF (vector), and SVG (editable) versions in this directory. All plots show full pretrained Mixtral 8×7B inference on four V100 GPUs, with all trained experts and original top-2 routing. These are prompt-processing throughput results, not autoregressive generation speed or communication-only replay.

## 1. Main positive result: placement

![GPU placement throughput comparison](01-placement-gain.png)

Using identical NCCL code, selected placement [4,7,6,5] improves median aggregate throughput over default [2,3,4,5] by **7.7%, 21.3%, and 20.1%** for the three shown batch/sequence shapes (batch is per GPU). At batch 1 × 1,024 tokens, this is **7,499 → 9,094 prompt tokens/s**. Bars pool six input-trial conditions per shape and placement from two fresh processes each, run in A–B–B–A order. Dots show each condition; each condition uses the median of three timed calls. Shared-host trials do not establish independent-day significance.

[Vector PDF](01-placement-gain.pdf) · [Editable SVG](01-placement-gain.svg) · Sources: `../followup/full-placement-{0,1,2,3}.json`

## 2. Mechanism ablation: lower overhead, but no NCCL win

![Scheduler implementation ablations](02-scheduler-ablations.png)

Endpoint ordering removes global stage barriers; caching reuses schedules and offsets. Both improve these custom implementations, but the best tested topology variant achieves **0.934× same-placement NCCL throughput** overall. Each bar is the geometric mean of 18 matched candidate/reference throughput ratios (six input shapes × three trials). Placement and expert ownership are held fixed. Cached cases use repeated inputs; separate cold-call diagnostics are excluded. Ratios below one favor NCCL. The result concerns this implementation, not every possible topology-aware scheduler.

[Vector PDF](02-scheduler-ablations.pdf) · [Editable SVG](02-scheduler-ablations.svg) · Source: `../followup/full-ablation.json`

## 3. Working with shared capacity

![Capacity-aware placement under contention](03-shared-capacity.png)

The full model runs with asymmetric expert ownership on GPUs [2,5,6,7]: one expert/layer on the constrained rank, with three/two/two rotating across the other ranks. No trained experts are omitted, no tokens are dropped, and weights remain FP16. This is static placement at admission, not live migration. Each bar is the median of three input-trial throughputs, with three timed calls per condition. Every method uses the same placement and ownership. A contiguous metadata gather is essentially tied with NCCL (**0.9999×** geometric mean across 18 matched inputs). This demonstrates feasibility under recorded contention, not an isolated contention penalty or a speedup over balanced placement on other hardware conditions. Repeated-input cached conditions are shown; cold-call diagnostics are separate.

[Vector PDF](03-shared-capacity.pdf) · [Editable SVG](03-shared-capacity.svg) · Source: `../followup/full-adaptive-batches.json`

## Reproduction and verification

Run from the repository root, with Python, NumPy, and Matplotlib installed:

```bash
bin/python experiments/followup/plot_presentation.py
```

The generator reads committed complete datasets and checks verification flags/sample counts. [Source hashes](source-sha256.json) identify the exact inputs. Values are computed directly from those measurements, without fitted or fabricated points. No confidence interval or statistical significance is claimed. All bar axes start at zero; the scheduler reference line is NCCL = 1. See the [audited follow-up report](../followup/SUMMARY.md) for coverage, correctness checks, contention snapshots, and limits. Earlier RL/decode results are available in the original report but are outside this focused figure set.
