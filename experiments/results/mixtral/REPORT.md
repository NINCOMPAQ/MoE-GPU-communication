# Pretrained Mixtral 8x7B: measured experimental results

## What actually ran

This experiment loads the actual `mistralai/Mixtral-8x7B-v0.1` checkpoint, pinned to revision `fc7ac94680e38d7348cfa806e51218e6273104b0`. It executes all 32 layers with the pretrained router and all eight pretrained experts per layer. The original top-2 routing rule is retained. Checkpoint BF16 tensors are converted to FP16 for the V100s; there is no quantization, runtime CPU offload, weight training, or expert substitution.

Four V100-SXM2-32GB GPUs are used per process group. Each rank holds two experts per layer; attention, router, normalization, embedding, and LM head are replicated. Different ranks process different input text. Real token activations travel through NCCL dispatch/combine; this is expert parallelism, not automatic whole-layer placement.

WikiText-2-raw-v1 test text supplies the inputs. The saved token stream, dataset fingerprint, text hash, and tokenizer revision identify the workload. Batch size is one sequence per rank; prompt lengths are 128, 512, and 1024. Five distinct input trials are matched across methods. Each prefill condition has three timed full-model calls following untimed verification/warmup. The maximum rank wall-clock time, from input IDs already resident on GPU through completion of all logits, is used to compute aggregate prompt tokens/s. Tokenization, model loading, and separate profiling passes are excluded.

Autoregressive decoding uses the real KV cache, a 128-token WikiText prompt per GPU, greedy token selection, and exactly 32 incremental calls after prefill, with no early EOS termination. Three distinct input trials are matched across methods. Prefill and its first-token prediction are excluded from the decode timer; generated tokens/s counts the 32 further predictions per rank. These rates are distinct from prompt tokens/s. One timed decode sequence is saved per trial/method. No training throughput or serving latency under concurrent users is claimed.

## Measured latency and throughput

Numbers are medians over input-trial medians. Throughput sums tokens across four ranks; it is not per-GPU throughput.

| Mapping | Phase | Prompt tokens/GPU | Method | Latency ms | Tokens/s |
|---|---|---|---|---|---|
| trained-best | prefill | 128 | nccl | 138.25 | 3703.5 |
| trained-best | prefill | 128 | birkhoff | 351.56 | 1456.3 |
| trained-best | prefill | 128 | topology | 272.62 | 1878.1 |
| trained-best | prefill | 512 | nccl | 248.23 | 8250.3 |
| trained-best | prefill | 512 | birkhoff | 437.77 | 4678.3 |
| trained-best | prefill | 512 | topology | 340.82 | 6009.0 |
| trained-best | prefill | 1024 | nccl | 449.25 | 9117.5 |
| trained-best | prefill | 1024 | birkhoff | 608.42 | 6732.2 |
| trained-best | prefill | 1024 | topology | 525.62 | 7792.7 |
| trained-best | decode | 128 | nccl | 3839.30 | 33.3 |
| trained-best | decode | 128 | birkhoff | 6107.17 | 21.0 |
| trained-best | decode | 128 | topology | 6264.09 | 20.4 |
| trained-default | prefill | 128 | nccl | 147.81 | 3464.0 |
| trained-default | prefill | 128 | birkhoff | 367.27 | 1394.1 |
| trained-default | prefill | 128 | topology | 304.59 | 1681.0 |
| trained-default | prefill | 512 | nccl | 298.97 | 6850.3 |
| trained-default | prefill | 512 | birkhoff | 515.40 | 3973.6 |
| trained-default | prefill | 512 | topology | 450.79 | 4543.1 |
| trained-default | prefill | 1024 | nccl | 547.76 | 7477.8 |
| trained-default | prefill | 1024 | birkhoff | 740.15 | 5534.0 |
| trained-default | prefill | 1024 | topology | 693.12 | 5909.5 |
| trained-default | decode | 128 | nccl | 3592.82 | 35.6 |
| trained-default | decode | 128 | birkhoff | 5643.03 | 22.7 |
| trained-default | decode | 128 | topology | 6015.15 | 21.3 |

![Pretrained throughput](trained-throughput.png)

## Measured communication

Layer profiles are separate instrumented full-model passes. They synchronize around phases and are not included in throughput samples. layer-communication.csv reports maximum-rank dispatch, combine, metadata, expert compute, and decision times, actual off-diagonal payload bytes, achieved aggregate payload bandwidth, and expert load skew. Hardware link counters are not collected; achieved bytes/time is not physical link utilization.

![Trained routing communication](trained-communication.png)

## Correctness and controls

- trained-best, physical GPUs [4, 7, 6, 5]: every expected local/replicated parameter was loaded from the checkpoint; 12,879,925,248 parameters/rank. Unmodified HF MoE forwards checked layers 0, 15, 31 on all four ranks (12 passing checks). Every full-model transport comparison passed; greedy decoding sequences matched NCCL exactly across methods. Loading allocated 24.99 GiB/rank before runtime buffers.
- trained-default, physical GPUs [2, 3, 4, 5]: every expected local/replicated parameter was loaded from the checkpoint; 12,879,925,248 parameters/rank. Unmodified HF MoE forwards checked layers 0, 15, 31 on all four ranks (12 passing checks). Every full-model transport comparison passed; greedy decoding sequences matched NCCL exactly across methods. Loading allocated 24.99 GiB/rank before runtime buffers.

The independent layer reference temporarily loads the six remote experts and uses Hugging Face’s unmodified MixtralSparseMoeBlock on the actual pretrained hidden states. The acceptance bounds are relative L2 and maximum error normalized by reference amplitude below 1%; actual errors are saved by rank. Full-model cross-transport comparisons require relative logits L2 error below 1% and tokenwise argmax agreement above 99% on every rank. Saved full-model diagnostic error fields are rank 0; passing flags require all four ranks.

The NCCL baseline is variable-split all_to_all_single. Birkhoff staging and topology-aware staging use exactly the same trained experts, inputs, payload dtype, and routing. Staged methods charge application stage fences and Python scheduling to end-to-end timing. The topology heuristic uses the earlier measured pair-cost model, with byte scaling adjusted for FP16. NCCL_IB_DISABLE=1 is applied consistently because the prior default transport encountered an IB protection error.

The best mapping was selected by the earlier synthetic-traffic surrogate placement search; it is not an empirically optimal placement for Mixtral. The default mapping is [2,3,4,5]; the selected mapping is [4,7,6,5]. Conditions use randomized method order within matched input blocks. Placement process groups run sequentially on a shared machine, so placement differences can be confounded by time and background activity.

## Interpretation and scope

Use the measured latency and tokens/s above to judge performance. Model-cost prediction accuracy is a supporting diagnostic only. speedups.csv gives matched-input time ratios and 95% percentile bootstrap intervals over input trials (5,000 draws). These intervals describe the sampled inputs within these jobs, not independent-day reproducibility. Five prefill trials and three decode trials do not support a broad significance claim.

This is pretrained-model inference with a custom reference PyTorch expert-parallel runtime. It is not a tuned vLLM/DeepSpeed serving deployment, model fine-tuning, or a replacement for serving-system benchmarks. The original proposal’s optional learned policy, expert migration, and relays are not implemented. Three-GPU full-precision inference has not been measured; all results here use four GPUs.

## Artifacts and reproduction

- `trained-best.json`, `trained-default.json`: exact checkpoint identity, software versions, raw samples, trained routing traces, verification metrics, decoded continuations, and runtime settings.
- `measurements.csv`, `summary.csv`, `speedups.csv`: latency/throughput tables and matched-trial comparisons.
- `layer-communication.csv`: phase times, actual bytes, and expert skew.
- `checkpoint.json`, `input-tokens.json`: model and workload provenance.
- Source and launch instructions: `../../mixtral/README.md`.

References: [official checkpoint](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1), [Mixtral architecture paper](https://arxiv.org/abs/2401.04088), [Transformers 4.46.3 implementation](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/mixtral/modeling_mixtral.py).
