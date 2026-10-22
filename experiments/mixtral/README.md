# Actual pretrained Mixtral 8x7B experiments

This directory runs **mistralai/Mixtral-8x7B-v0.1**, exact checkpoint revision `fc7ac94680e38d7348cfa806e51218e6273104b0`, with its trained router and all trained expert weights.

Results and interpretation: [../results/mixtral/REPORT.md](../results/mixtral/REPORT.md).

## Runtime and workload

- Four V100-SXM2-32GB GPUs; two of eight experts per rank in every one of 32 layers. The original top-2-per-token rule is unchanged. Attention and other non-expert weights are replicated, with different sequences on different ranks.
- Checkpoint BF16 values are converted to FP16 for V100 inference. No quantization, runtime CPU offload, token dropping, or expert migration.
- Public Hugging Face Transformers 4.46.3 decoder/attention/expert modules, with a custom direct-transfer expert-parallel MoE forward. This is not a vLLM or DeepSpeed serving performance claim.
- WikiText-2-raw-v1 test tokens. Batch one sequence/rank; context lengths 128, 512, 1024; five input trials; randomized method order per matched input block. Three timed prefill repetitions per condition.
- Separate fixed-length cached greedy decoding: 128-token prompt per rank, three input trials, 32 incremental calls per timed sequence. Prefill is outside the decode timer. Prompt tokens/s and autoregressively generated tokens/s are reported separately.
- NCCL variable-split All-to-All(v), Birkhoff staging, and topology-aware staging. The staged methods include planning and stage fences in end-to-end timing.
- Default mapping [2,3,4,5] and earlier surrogate-model-selected mapping [4,7,6,5]. The latter is not an oracle optimum for Mixtral.
- Three representative pretrained layers are checked against HF's unmodified complete MoE forward on each rank. Full-model method outputs and greedy decode continuations are also checked. Tiny random models in test files are strictly code validation and do not appear in experimental measurements.

## Run from the moe-env root

Dependencies are recorded in `experiments/results/mixtral/requirements-lock.txt`. Downloading requires about 87 GiB of checkpoint storage, in addition to the environment and workload. Host RAM is used for file-backed checkpoint loading; all inference weights are resident on the selected GPUs during timing.

```bash
bin/python experiments/mixtral/download.py
bin/python experiments/mixtral/prepare_data.py
bin/python experiments/mixtral/run.py
bin/python experiments/mixtral/analyze.py
bin/python experiments/mixtral/paper.py
```

`run.py` runs jobs sequentially and rejects selected GPUs with apparent existing work. This does not reserve the GPUs or fabric. It reuses completed pretrained output files. Archive/remove those outputs to perform fresh runs. Every job uses `NCCL_IB_DISABLE=1`, consistent with the original calibration after an IB transport error. The launch log and per-job logs are retained.

`prepare_data.py` fetches WikiText and writes the exact token stream and data fingerprint. Reuse the saved `input-tokens.json` for exact workload reproduction, as upstream dataset revisions can change. Source offsets are deterministic: `1000 + trial*18000 + rank*2500`, with the requested context length.

## Validation commands

Only run when the four listed GPUs are available:

```bash
CUDA_VISIBLE_DEVICES=4,7,6,5 NCCL_IB_DISABLE=1 OMP_NUM_THREADS=1 bin/torchrun --standalone --nproc-per-node=4 experiments/mixtral/test_ep.py
CUDA_VISIBLE_DEVICES=4,7,6,5 NCCL_IB_DISABLE=1 OMP_NUM_THREADS=1 bin/torchrun --standalone --nproc-per-node=4 experiments/mixtral/test_full.py
```

The first is a code-only unit test comparing unequal/hotspot/empty-source routing against the original HF MoE block for all three communication methods. The second validates manual checkpoint loading, full decoder computation, and KV-cache continuation against an unmodified full tiny HF model. `validation-only-tiny-checkpoint/` is test output, not the pretrained checkpoint and not research data.

## Artifacts

- `trained-best.json`, `trained-default.json`: actual pretrained-model timing samples, verification metrics, routing traces, and generated continuations.
- `measurements.csv`, `summary.csv`, `speedups.csv`: measured latency/throughput and matched-input ratios.
- `layer-communication.csv`: separate instrumented dispatch/combine, metadata, decision, compute, bytes, effective bandwidth, and expert skew.
- `checkpoint.json`: exact model identity and checkpoint revision.
- `input-tokens.json`: saved real-text token stream and data provenance.
- `trained-throughput.*`, `trained-communication.*`: scientific figures.

Times include the custom Python runtime and NCCL operations. They do not establish the maximum performance attainable with a tuned serving implementation. This study measures inference, not training. Optional learned scheduling, explicit relays, and dynamic expert movement are outside this run.
