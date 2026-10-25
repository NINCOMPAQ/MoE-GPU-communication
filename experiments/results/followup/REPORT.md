# Follow-up: transfer dependencies, schedule reuse, and larger prefill batches

## Scope and status

Existing baseline datasets are unchanged. This follow-up tests specific implementation costs before adding scheduler complexity. The engine exposes strict global stage fences, endpoint-ordered stages, schedule/offset reuse, and prebuilt transfer-operation replay. Removing global fences permits different global stages to overlap while each endpoint preserves its own transfer order. It is a changed execution model, not a claim that the same globally synchronized stages got cheaper.

Only GPUs 5,6,7 were initially idle. Other users owned the active jobs on GPUs 0–4. All follow-up jobs have now completed. See SUMMARY.md for audited coverage, adaptive placement, and ABBA comparisons. The queue status and retained complete checkpoints record completion.

## Correctness

- GPUs [5, 6, 7]: 301 exact int64 payload checks passed under recorded demand, all-zero traffic, hotspots, and sparse communication. Source/destination identity and element position are verified; no model weights are generated.
- GPUs [3, 5, 6, 7]: 301 exact int64 payload checks passed under recorded demand, all-zero traffic, hotspots, and sparse communication. Source/destination identity and element position are verified; no model weights are generated.

## Completed trained-route communication replay

Replay uses actual recorded pretrained Mixtral dispatch/combine sizes with FP16 sentinel payloads, not expert computation. Three-rank replay groups the original four logical ranks as [0,1], [2], [3] and sums their directed byte demand; it is not a three-GPU full-model inference result. Volume factors 4 and 8 are controlled message-size scaling, not measured model batches.

For each of 16 held-out recorded matrices, three volume factors, two cache states, three trial repetitions, and nine methods are randomly interleaved. Five timed calls follow two warmups. All methods include the same traffic-row gather and CPU materialization. Source/target allocation and sentinel construction are outside timing. Maximum-rank completion is reduced after timing. Every condition is payload verified.

Cold-cache conditions clear the plan cache before every timed call; warm-cache conditions retain plans from the verified warmup. Uncached methods recompute and validate schedules in both cases; cache hits also amortize that validation cost. A cache hit reuses CPU stage/offset descriptions but builds fresh views over current buffers; the full-model path does not keep stale activation tensors. Prebuilt replay constructs transfer operations outside timing using persistent buffers and is an execution-only bound, not full-model performance.

| Run | Cache | Volume factor | Candidate / reference | Measured benefit |
|---|---|---|---|---|
| replay-three | cold | 1 | birkhoff_endpoint / birkhoff_fenced | 1.491x |
| replay-three | cold | 1 | birkhoff_cached / birkhoff_endpoint | 1.017x |
| replay-three | cold | 1 | birkhoff_prebuilt / nccl | 0.592x |
| replay-three | cold | 4 | birkhoff_endpoint / birkhoff_fenced | 1.370x |
| replay-three | cold | 4 | birkhoff_cached / birkhoff_endpoint | 1.011x |
| replay-three | cold | 4 | birkhoff_prebuilt / nccl | 0.623x |
| replay-three | cold | 8 | birkhoff_endpoint / birkhoff_fenced | 1.343x |
| replay-three | cold | 8 | birkhoff_cached / birkhoff_endpoint | 1.019x |
| replay-three | cold | 8 | birkhoff_prebuilt / nccl | 0.650x |
| replay-three | warm | 1 | birkhoff_endpoint / birkhoff_fenced | 1.467x |
| replay-three | warm | 1 | birkhoff_cached / birkhoff_endpoint | 1.076x |
| replay-three | warm | 1 | birkhoff_prebuilt / nccl | 0.576x |
| replay-three | warm | 4 | birkhoff_endpoint / birkhoff_fenced | 1.331x |
| replay-three | warm | 4 | birkhoff_cached / birkhoff_endpoint | 1.098x |
| replay-three | warm | 4 | birkhoff_prebuilt / nccl | 0.646x |
| replay-three | warm | 8 | birkhoff_endpoint / birkhoff_fenced | 1.305x |
| replay-three | warm | 8 | birkhoff_cached / birkhoff_endpoint | 1.055x |
| replay-three | warm | 8 | birkhoff_prebuilt / nccl | 0.659x |
| replay-three | cold | 1 | topology_endpoint / topology_fenced | 1.211x |
| replay-three | cold | 1 | topology_cached / topology_endpoint | 1.090x |
| replay-three | cold | 1 | topology_prebuilt / nccl | 0.642x |
| replay-three | cold | 4 | topology_endpoint / topology_fenced | 1.268x |
| replay-three | cold | 4 | topology_cached / topology_endpoint | 1.020x |
| replay-three | cold | 4 | topology_prebuilt / nccl | 0.672x |
| replay-three | cold | 8 | topology_endpoint / topology_fenced | 1.197x |
| replay-three | cold | 8 | topology_cached / topology_endpoint | 1.024x |
| replay-three | cold | 8 | topology_prebuilt / nccl | 0.673x |
| replay-three | warm | 1 | topology_endpoint / topology_fenced | 1.342x |
| replay-three | warm | 1 | topology_cached / topology_endpoint | 1.226x |
| replay-three | warm | 1 | topology_prebuilt / nccl | 0.698x |
| replay-three | warm | 4 | topology_endpoint / topology_fenced | 1.213x |
| replay-three | warm | 4 | topology_cached / topology_endpoint | 1.180x |
| replay-three | warm | 4 | topology_prebuilt / nccl | 0.713x |
| replay-three | warm | 8 | topology_endpoint / topology_fenced | 1.247x |
| replay-three | warm | 8 | topology_cached / topology_endpoint | 1.177x |
| replay-three | warm | 8 | topology_prebuilt / nccl | 0.720x |

Benefit is matched-reference completion time divided by candidate time, geometric mean across case/trial pairs; above one favors the candidate. Summary CSVs retain median latency, scheduling cost, cache-hit fraction, and actual remote bytes; replay-samples.csv retains individual timing samples. These descriptive comparisons do not establish across-day significance. Background activity is shared across the host/fabric.

## Completed actual pretrained full-model follow-up

| Run | Batch/GPU | Tokens/sequence | Method | Cache | Median tokens/s |
|---|---|---|---|---|---|
| full-ablation | 1 | 128 | birkhoff_cached | cold_call | 2710.4 |
| full-ablation | 1 | 128 | birkhoff_cached | repeated_input | 2766.5 |
| full-ablation | 1 | 128 | birkhoff_endpoint | repeated_input | 2546.4 |
| full-ablation | 1 | 128 | birkhoff_fenced | repeated_input | 1573.6 |
| full-ablation | 1 | 128 | nccl | repeated_input | 3745.4 |
| full-ablation | 1 | 128 | topology_cached | cold_call | 2937.9 |
| full-ablation | 1 | 128 | topology_cached | repeated_input | 3279.5 |
| full-ablation | 1 | 128 | topology_endpoint | repeated_input | 2958.2 |
| full-ablation | 1 | 128 | topology_fenced | repeated_input | 2144.4 |
| full-ablation | 1 | 512 | birkhoff_cached | cold_call | 6756.7 |
| full-ablation | 1 | 512 | birkhoff_cached | repeated_input | 6819.0 |
| full-ablation | 1 | 512 | birkhoff_endpoint | repeated_input | 6766.5 |
| full-ablation | 1 | 512 | birkhoff_fenced | repeated_input | 4710.6 |
| full-ablation | 1 | 512 | nccl | repeated_input | 8162.4 |
| full-ablation | 1 | 512 | topology_cached | cold_call | 7010.4 |
| full-ablation | 1 | 512 | topology_cached | repeated_input | 7528.4 |
| full-ablation | 1 | 512 | topology_endpoint | repeated_input | 7042.8 |
| full-ablation | 1 | 512 | topology_fenced | repeated_input | 5953.6 |
| full-ablation | 1 | 1024 | birkhoff_cached | cold_call | 8208.2 |
| full-ablation | 1 | 1024 | birkhoff_cached | repeated_input | 8258.5 |
| full-ablation | 1 | 1024 | birkhoff_endpoint | repeated_input | 8208.3 |
| full-ablation | 1 | 1024 | birkhoff_fenced | repeated_input | 6928.7 |
| full-ablation | 1 | 1024 | nccl | repeated_input | 9003.9 |
| full-ablation | 1 | 1024 | topology_cached | cold_call | 8254.4 |
| full-ablation | 1 | 1024 | topology_cached | repeated_input | 8554.9 |
| full-ablation | 1 | 1024 | topology_endpoint | repeated_input | 8292.7 |
| full-ablation | 1 | 1024 | topology_fenced | repeated_input | 7838.4 |
| full-ablation | 2 | 512 | birkhoff_cached | cold_call | 8186.4 |
| full-ablation | 2 | 512 | birkhoff_cached | repeated_input | 8257.4 |
| full-ablation | 2 | 512 | birkhoff_endpoint | repeated_input | 8221.9 |
| full-ablation | 2 | 512 | birkhoff_fenced | repeated_input | 6949.9 |
| full-ablation | 2 | 512 | nccl | repeated_input | 9131.7 |
| full-ablation | 2 | 512 | topology_cached | cold_call | 8376.0 |
| full-ablation | 2 | 512 | topology_cached | repeated_input | 8704.2 |
| full-ablation | 2 | 512 | topology_endpoint | repeated_input | 8396.1 |
| full-ablation | 2 | 512 | topology_fenced | repeated_input | 7907.3 |
| full-ablation | 2 | 1024 | birkhoff_cached | cold_call | 8961.2 |
| full-ablation | 2 | 1024 | birkhoff_cached | repeated_input | 9024.7 |
| full-ablation | 2 | 1024 | birkhoff_endpoint | repeated_input | 8956.1 |
| full-ablation | 2 | 1024 | birkhoff_fenced | repeated_input | 8123.9 |
| full-ablation | 2 | 1024 | nccl | repeated_input | 9635.8 |
| full-ablation | 2 | 1024 | topology_cached | cold_call | 8999.6 |
| full-ablation | 2 | 1024 | topology_cached | repeated_input | 9198.4 |
| full-ablation | 2 | 1024 | topology_endpoint | repeated_input | 9002.2 |
| full-ablation | 2 | 1024 | topology_fenced | repeated_input | 8751.7 |
| full-ablation | 4 | 512 | birkhoff_cached | cold_call | 9079.1 |
| full-ablation | 4 | 512 | birkhoff_cached | repeated_input | 9107.0 |
| full-ablation | 4 | 512 | birkhoff_endpoint | repeated_input | 9065.0 |
| full-ablation | 4 | 512 | birkhoff_fenced | repeated_input | 8292.6 |
| full-ablation | 4 | 512 | nccl | repeated_input | 9694.5 |
| full-ablation | 4 | 512 | topology_cached | cold_call | 9057.2 |
| full-ablation | 4 | 512 | topology_cached | repeated_input | 9246.9 |
| full-ablation | 4 | 512 | topology_endpoint | repeated_input | 9077.1 |
| full-ablation | 4 | 512 | topology_fenced | repeated_input | 8820.1 |
| full-adaptive | 1 | 128 | birkhoff_cached | cold_call | 1486.3 |
| full-adaptive | 1 | 128 | birkhoff_cached | repeated_input | 1489.7 |
| full-adaptive | 1 | 128 | nccl | repeated_input | 1509.8 |
| full-adaptive | 1 | 128 | nccl_fastmeta | repeated_input | 1512.2 |
| full-adaptive | 1 | 128 | topology_cached | cold_call | 1504.0 |
| full-adaptive | 1 | 128 | topology_cached | repeated_input | 1503.4 |
| full-adaptive | 1 | 512 | birkhoff_cached | cold_call | 3556.2 |
| full-adaptive | 1 | 512 | birkhoff_cached | repeated_input | 3593.9 |
| full-adaptive | 1 | 512 | nccl | repeated_input | 3881.3 |
| full-adaptive | 1 | 512 | nccl_fastmeta | repeated_input | 3879.7 |
| full-adaptive | 1 | 512 | topology_cached | cold_call | 3854.3 |
| full-adaptive | 1 | 512 | topology_cached | repeated_input | 3867.1 |
| full-adaptive-batches | 1 | 128 | birkhoff_cached | cold_call | 1486.6 |
| full-adaptive-batches | 1 | 128 | birkhoff_cached | repeated_input | 1486.7 |
| full-adaptive-batches | 1 | 128 | nccl | repeated_input | 1507.5 |
| full-adaptive-batches | 1 | 128 | nccl_fastmeta | repeated_input | 1508.6 |
| full-adaptive-batches | 1 | 128 | topology_cached | cold_call | 1497.1 |
| full-adaptive-batches | 1 | 128 | topology_cached | repeated_input | 1499.1 |
| full-adaptive-batches | 1 | 512 | birkhoff_cached | cold_call | 3549.8 |
| full-adaptive-batches | 1 | 512 | birkhoff_cached | repeated_input | 3543.9 |
| full-adaptive-batches | 1 | 512 | nccl | repeated_input | 3869.2 |
| full-adaptive-batches | 1 | 512 | nccl_fastmeta | repeated_input | 3883.3 |
| full-adaptive-batches | 1 | 512 | topology_cached | cold_call | 3858.2 |
| full-adaptive-batches | 1 | 512 | topology_cached | repeated_input | 3854.8 |
| full-adaptive-batches | 1 | 1024 | birkhoff_cached | cold_call | 4323.9 |
| full-adaptive-batches | 1 | 1024 | birkhoff_cached | repeated_input | 4316.9 |
| full-adaptive-batches | 1 | 1024 | nccl | repeated_input | 4636.7 |
| full-adaptive-batches | 1 | 1024 | nccl_fastmeta | repeated_input | 4606.4 |
| full-adaptive-batches | 1 | 1024 | topology_cached | cold_call | 4481.8 |
| full-adaptive-batches | 1 | 1024 | topology_cached | repeated_input | 4490.3 |
| full-adaptive-batches | 2 | 512 | birkhoff_cached | cold_call | 4364.8 |
| full-adaptive-batches | 2 | 512 | birkhoff_cached | repeated_input | 4361.8 |
| full-adaptive-batches | 2 | 512 | nccl | repeated_input | 4659.2 |
| full-adaptive-batches | 2 | 512 | nccl_fastmeta | repeated_input | 4656.4 |
| full-adaptive-batches | 2 | 512 | topology_cached | cold_call | 4548.9 |
| full-adaptive-batches | 2 | 512 | topology_cached | repeated_input | 4566.7 |
| full-adaptive-batches | 2 | 1024 | birkhoff_cached | cold_call | 5003.7 |
| full-adaptive-batches | 2 | 1024 | birkhoff_cached | repeated_input | 4999.6 |
| full-adaptive-batches | 2 | 1024 | nccl | repeated_input | 5159.5 |
| full-adaptive-batches | 2 | 1024 | nccl_fastmeta | repeated_input | 5161.9 |
| full-adaptive-batches | 2 | 1024 | topology_cached | cold_call | 5054.9 |
| full-adaptive-batches | 2 | 1024 | topology_cached | repeated_input | 5060.1 |
| full-adaptive-batches | 4 | 512 | birkhoff_cached | cold_call | 5049.3 |
| full-adaptive-batches | 4 | 512 | birkhoff_cached | repeated_input | 5047.5 |
| full-adaptive-batches | 4 | 512 | nccl | repeated_input | 5240.0 |
| full-adaptive-batches | 4 | 512 | nccl_fastmeta | repeated_input | 5228.6 |
| full-adaptive-batches | 4 | 512 | topology_cached | cold_call | 5118.4 |
| full-adaptive-batches | 4 | 512 | topology_cached | repeated_input | 5103.1 |
| full-placement-0 | 1 | 128 | nccl | repeated_input | 3510.3 |
| full-placement-0 | 1 | 1024 | nccl | repeated_input | 7478.9 |
| full-placement-0 | 2 | 1024 | nccl | repeated_input | 8030.2 |
| full-placement-1 | 1 | 128 | nccl | repeated_input | 3785.4 |
| full-placement-1 | 1 | 1024 | nccl | repeated_input | 9095.5 |
| full-placement-1 | 2 | 1024 | nccl | repeated_input | 9664.2 |
| full-placement-2 | 1 | 128 | nccl | repeated_input | 3777.9 |
| full-placement-2 | 1 | 1024 | nccl | repeated_input | 9091.8 |
| full-placement-2 | 2 | 1024 | nccl | repeated_input | 9642.8 |
| full-placement-3 | 1 | 128 | nccl | repeated_input | 3509.5 |
| full-placement-3 | 1 | 1024 | nccl | repeated_input | 7503.8 |
| full-placement-3 | 2 | 1024 | nccl | repeated_input | 8037.3 |

## Sources and reproduction

- `experiments/followup/engine.py`: endpoint ordering and cache semantics.
- `test_transport.py`: exact-element transport verification.
- `replay.py`: measured trained-route communication ablations.
- `full_model.py`: unchanged pretrained experts/router with the follow-up transfer engine, reference checks, larger batches, and cache-state separation.
- `run.py`: detached availability-aware queue.

PyTorch/NCCL require matched send/receive counts/types and consistent ordering for repeated transfers between a pair. Every matching group uses grouped send/recv and waits for its endpoint work; the process group is initialized collectively before point-to-point calls. References: [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html), [NCCL point-to-point](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html).
