> Completed: [audited results](../results/followup/SUMMARY.md), 342 full-model conditions and 2,592 replay conditions.

# Follow-up experiments

[Live study report](../results/followup/REPORT.md) and [queue status](../results/followup/STATUS.json).

The earlier results are preserved. This study isolates global stage fences, CPU schedule/offset reuse, prebuilt point-to-point operations, and larger actual pretrained Mixtral prefill batches. No RL retraining is added because the previous six policies converged on fixed NCCL and paid additional control overhead.

- `engine.py`: strict global stages versus endpoint-ordered stages, with CPU LRU caching. Endpoint ordering permits overlap of global stages while preserving each endpoint's order and local work dependencies. It is a changed execution model.
- `test_transport.py`: exact-element correctness, including changing recorded demand, zero and sparse cases. No model weights are generated.
- `replay.py`: communication replay using recorded pretrained Mixtral demand. Three-rank demand sums original groups [0,1], [2], [3]. This is explicitly not three-GPU full-model inference. Volume scaling is controlled replay, not real batch throughput.
- `full_model.py`: actual unchanged pretrained Mixtral weights/router, reference comparisons, multiple batch/context shapes, and separate repeated-input/warm-plan versus cold-call timings. CPU caches store stage/offset descriptions; no stale activation buffers or tokens are reused.
- `run.py`: detached queue, waiting for idle GPUs and refusing occupied devices. Four idle GPUs are required for the actual model. The final placement comparison runs A/B/B/A with original default and selected mappings, fixed input trials, and NCCL only.

Run from the project root:

```bash
CUDA_VISIBLE_DEVICES=5,6,7 NCCL_IB_DISABLE=1 OMP_NUM_THREADS=1 bin/torchrun --standalone --nproc-per-node=3 experiments/followup/test_transport.py
CUDA_VISIBLE_DEVICES=5,6,7 NCCL_IB_DISABLE=1 OMP_NUM_THREADS=1 bin/torchrun --standalone --nproc-per-node=3 experiments/followup/replay.py --label replay-three
nohup setsid bin/python experiments/followup/run.py >> experiments/results/followup/queue.log 2>&1 < /dev/null &
```

Check availability before launching the direct commands. The queue automatically analyzes completed data and keeps pending four-GPU tests separate. Its status must say complete before claiming that the full follow-up finished. Cache hits, timing samples, errors, and source hashes are recorded. Scripts use the existing downloaded pretrained checkpoint and real WikiText token stream; large inputs/raw outputs remain on the DGX.

Adaptive follow-up: `adaptive_runtime.py` retains all pretrained FP16 weights and top-2 routing. A constrained rank owns expert 0 in every layer; the other ranks rotate ownership of three/two/two experts. NCCL and candidates use identical ownership. `nccl_fastmeta` tests one contiguous routing-count gather and host copy. Full-model outputs are checked against the same-placement NCCL reference; fresh independent HF layer validation is explicitly skipped for these runs. Contention snapshots are retained per input block. Larger adaptive batches run automatically before the original idle-device studies.

## Integrated paper

The [combined paper](../results/project-results.pdf) integrates the original study and follow-ups. Rebuild its compact figures and PDF with `bin/python experiments/followup/build_paper.py`. The LaTeX source is maintained in `experiments/results/project-results.tex`; the legacy RL finalizer preserves this integrated source. Building requires Matplotlib, NumPy, and a working `pdflatex` installation and performs no GPU experiments.
