# MoE GPU communication on a DGX-1

Topology-aware communication experiments using the **pretrained Hugging Face Mixtral 8x7B** checkpoint on four V100-SXM2-32GB GPUs, plus supporting three/four-rank network benchmarks and a measured RL scheduling extension.

- [Plots for project discussion (PNG, vector figures, and a three-page PDF)](experiments/results/presentation/README.md)
- [Completed follow-up experiments: adaptive placement, batch sweeps, ABBA repeats](experiments/results/followup/SUMMARY.md)
- [Final results](experiments/FINAL_REPORT.md)
- [Compiled research paper](experiments/results/project-results.pdf) and [editable LaTeX](experiments/results/project-results.tex)
- [Pretrained Mixtral results](experiments/results/mixtral/REPORT.md)
- [RL training and held-out results](experiments/results/rl/REPORT.md)
- [Original proposal](experiments/research-plan.tex) and [completion audit](experiments/PROJECT_STATUS.md)

## Findings

At 1,024 input tokens per GPU, the selected mapping achieved approximately **9,118 aggregate prompt tokens/s with NCCL**, versus **7,793 with topology staging**. Custom staging and learned policies did not outperform fixed NCCL overall after their overhead. Prompt processing and cached autoregressive generation are reported separately. These results describe the tested custom PyTorch expert-parallel runtime on a shared server, not an optimized serving-engine ceiling.

All model-performance results use `mistralai/Mixtral-8x7B-v0.1`, revision `fc7ac94680e38d7348cfa806e51218e6273104b0`, all 32 pretrained layers, all eight trained experts per layer, and its original top-2 router. Random-weight model experiment results have been removed.

## Source and reproduction

- [Mixtral runtime and launch instructions](experiments/mixtral/README.md)
- [RL policy and evaluation instructions](experiments/rl/README.md)
- [Supporting communication experiments](experiments/README.md)

The recorded environment is in [requirements-lock.txt](experiments/results/mixtral/requirements-lock.txt). The original launchers expect a Python virtual environment at the checkout root (`bin/python`); on another machine, create that environment or adapt the interpreter paths before launching. Runs require the documented GPUs and sufficient storage for the downloaded checkpoint. Check GPU availability before running experiments on a shared server.

## Included and excluded artifacts

This repository includes code, reports, PDF/PNG figures, CSV summaries, compact raw results, and the small trained RL policy checkpoints. Supporting hardware calibration is included because the schedulers use its cost model; those network measurements are not Mixtral model throughput.

The Python/CUDA environment, downloaded Mixtral weights, archive bundles, logs, caches, and raw input/trace/sample files larger than 1 MiB are excluded by `.gitignore`. They remain on the DGX. [LOCAL_ONLY_FILES.json](experiments/LOCAL_ONLY_FILES.json) records the omitted project artifacts and their checksums. Downloading the checkpoint and preparing the inputs is handled by the supplied scripts; regenerating excluded timing files requires rerunning the experiments. Summary CSVs and figures are readable without the large raw files.

Dynamic expert migration and explicit multi-hop relaying remain proposal stretch goals and are not implemented. Hardware NVLink throughput counters reported N/A; achieved payload bandwidth is reported instead.
