# Completed Mixtral follow-up experiments

All planned follow-up jobs completed. This supplements the original study; original baseline datasets are unchanged.

## Findings

Topology-aware GPU placement improves NCCL throughput in the alternating A–B–B–A process order. A is [2,3,4,5]; B is [4,7,6,5]. Both run identical NCCL code and three real-text input trials per shape per process.

| Batch/GPU | Tokens/sequence | Default tokens/s | Selected tokens/s | Gain |
|---|---|---|---|---|
| 1 | 128 | 3509.9 | 3781.7 | 7.7% |
| 1 | 1024 | 7498.9 | 9093.6 | 21.3% |
| 2 | 1024 | 8036.6 | 9654.8 | 20.1% |

Custom scheduling does not beat same-placement NCCL overall. Larger actual batches reach 2,048 prompt tokens/GPU (batch 2 × 1,024 and batch 4 × 512). The contiguous routing-metadata gather is effectively tied with NCCL. Removing global fences and caching plans improve custom implementations relative to their own slower versions, without establishing a win over NCCL.

| Run | Candidate | Geometric mean speedup vs NCCL | Matched inputs |
|---|---|---|---|
| full-adaptive | birkhoff_cached | 0.9549× | 6 |
| full-adaptive | nccl_fastmeta | 1.0007× | 6 |
| full-adaptive | topology_cached | 0.9967× | 6 |
| full-adaptive-batches | birkhoff_cached | 0.9524× | 18 |
| full-adaptive-batches | nccl_fastmeta | 0.9999× | 18 |
| full-adaptive-batches | topology_cached | 0.9806× | 18 |
| full-ablation | birkhoff_cached | 0.8736× | 18 |
| full-ablation | birkhoff_endpoint | 0.8611× | 18 |
| full-ablation | birkhoff_fenced | 0.6860× | 18 |
| full-ablation | topology_cached | 0.9337× | 18 |
| full-ablation | topology_endpoint | 0.8866× | 18 |
| full-ablation | topology_fenced | 0.7989× | 18 |

## Coverage and correctness

- 342 completed full pretrained Mixtral timing conditions: 36 adaptive small-prefill, 108 adaptive batch-sweep, 162 balanced-placement scheduler ablations, and 36 ABBA placement conditions. Cold-cache diagnostic calls are included in these counts; they are separated from repeated-input comparisons.
- 2,592 communication-only conditions using recorded pretrained routes, with three grouped ranks and controlled traffic-volume scaling. These are not full-model throughput measurements.
- 602 exact integer transport checks across three/four ranks, covering all seven transport modes and recorded, zero, hotspot, and sparse demand.
- Every full-model condition passed output comparison with its same-placement NCCL reference. The balanced four-GPU jobs additionally reran independent HF checks at layers 0, 15, and 31. Adaptive jobs explicitly skipped fresh independent HF checks and retained the original validated checkpoint/implementation plus current NCCL output checks.

## Adaptive placement under contention

Adaptive jobs used GPUs [2,5,6,7]. Rank 0 owns one expert/layer; the other ranks rotate three/two/two expert ownership across layers. All eight pretrained experts remain resident and active, with the original top-2 router, FP16 weights, and no token dropping or quantization. This is a static capacity-aware placement selected at job admission, not live expert migration. Candidates and the NCCL reference use identical ownership. Admission and per-input hardware snapshots are retained; timing charges normal model/communication work.

An earlier shared balanced-placement attempt produced partial data and did not finish. Those records remain local as failure diagnostics and are excluded from every completed count and comparison.

## Reproduction and limits

Run `bin/python experiments/followup/finalize.py` to audit saved complete datasets and regenerate reports. Use `run.py` for GPU experiments; it reuses completed checkpoints. See [instructions](../../followup/README.md), [detailed ablations](REPORT.md), [full-model samples](full-model-summary.csv), [scheduler comparisons](scheduler-comparison.csv), and [placement comparisons](placement-comparison.csv). Small complete full-model JSON files include individual timing samples, verification metrics, checkpoint identity, and contention snapshots. Larger original replay inputs remain on the DGX; `replay-samples.csv` retains all replay timing samples.

ABBA reduces simple run-order confounding but is not independent-day replication or controlled interference. Within-job trials and three timed calls do not establish statistical significance for tiny effects. Adaptive placement experiments measure an implementation that fits shared capacity, not a comparison against a balanced placement that cannot fit that same capacity. All scheduler ratios hold ownership/mapping fixed. NVLink hardware utilization is not inferred from payload throughput. The [integrated paper](../project-results.pdf) now incorporates these follow-up results; this document retains the detailed follow-up audit.
