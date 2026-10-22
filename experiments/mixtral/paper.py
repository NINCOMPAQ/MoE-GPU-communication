"""Generate a pretrained-model results paper strictly from completed outputs."""
import csv
import json
import statistics as st
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'results/mixtral'
summary=list(csv.DictReader((OUT/'summary.csv').open()))
measurements=list(csv.DictReader((OUT/'measurements.csv').open()))
profiles=list(csv.DictReader((OUT/'layer-communication.csv').open()))
rows=[]
for r in summary:
    if r['phase']=='prefill' and int(r['context'])==512:continue
    rows.append(f"{r['run'].removeprefix('trained-')} & {r['phase']} & {r['context']} & {r['method']} & {float(r['median_ms']):.1f} & {float(r['median_tokens_s']):.1f} "+r'\\')
profile_rows=[]
for label in ('trained-best','trained-default'):
    for method in ('nccl','birkhoff','topology'):
        selected=[r for r in profiles if r['run']==label and r['method']==method and int(r['context'])==1024]
        # Sum maximum-rank stage times across layers. These are separately profiled
        # communication totals, not an additive decomposition of end-to-end timing.
        dispatch=sum(float(r['dispatch_us']) for r in selected)/1000
        combine=sum(float(r['combine_us']) for r in selected)/1000
        profile_rows.append(f"{label.removeprefix('trained-')} & {method} & {dispatch:.1f} & {combine:.1f} "+r'\\')
tex=r'''\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{graphicx,amsmath,url}
\title{Topology-Aware MoE Communication on a V100 DGX-1: Experiments with Pretrained Mixtral 8x7B}
\author{Research project experiment report}
\date{October 22, 2026}
\begin{document}
\maketitle
\begin{abstract}
We execute the actual pretrained Mixtral 8x7B checkpoint on four 32-GiB V100 GPUs, distributing two of eight experts per layer onto each rank while retaining the trained top-2 router. This experiment uses real WikiText test inputs, all 32 pretrained layers, and cached autoregressive continuation. We compare NCCL All-to-All(v), FAST-inspired Birkhoff staging, and a topology-aware direct-transfer heuristic under two static GPU mappings. Results report full-model prompt processing and generated-token throughput separately, alongside instrumented communication times and actual routing traces. The measurements apply to this custom PyTorch expert-parallel runtime and do not claim optimal serving performance.
\end{abstract}
\section{Motivation and relationship to prior measurements}
The research proposal asks whether lightweight scheduling can exploit heterogeneous NVLink and system paths on a DGX-1. Earlier standalone experiments characterized available GPU pairs and compared schedulers on synthetic matrices. This report measures actual pretrained-model inference.

\section{Model and expert-parallel implementation}
We use \texttt{mistralai/Mixtral-8x7B-v0.1}, pinned to revision \texttt{fc7ac94680e38d7348cfa806e51218e6273104b0}. The checkpoint has approximately 46.7 billion parameters, eight trained feed-forward experts in each of 32 decoder layers, and top-2 routing~\cite{mixtral}. Top-2 chooses two experts per token; it does not limit GPU count. Every expert remains resident, and many tokens can collectively engage all four GPUs.

BF16 checkpoint values are converted to FP16 for the V100s. There is no quantization, training, runtime weight offload, token dropping, expert migration, or custom multi-hop forwarding. Rank $r$ holds experts $2r$ and $2r+1$ in every layer. Attention, embedding, normalization, routers, and the output head are replicated. Each rank processes different text, so the implementation creates genuine expert-parallel dispatch and combine exchanges.

Hugging Face Transformers 4.46.3 provides the decoder, SDPA attention, and expert MLP modules~\cite{hf}. A custom MoE forward computes the original trained router probabilities, selects and normalizes the top two weights, packs token copies by destination expert, gathers expert counts, dispatches activations, executes resident experts, returns outputs, restores token order, and combines the two weighted results. Every expected local or replicated parameter must load from the pretrained checkpoint; remaining meta parameters cause a failure.

The NCCL baseline uses variable-split \texttt{all\_to\_all\_single}. The FAST-inspired baseline pads remote demand into an integer Birkhoff decomposition and transmits real matching segments only. The topology heuristic greedily groups full edges by measured pair costs and selected contention factors, with the Birkhoff candidate as a model-cost fallback. It is not FAST's complete two-tier implementation~\cite{fast}. All staged methods charge Python planning and global stage fences to end-to-end timing. The original byte-based cost model is scaled for FP16 elements.

\section{Hardware, placement, and inputs}
Each process group uses exactly four V100-SXM2-32GB GPUs on a shared eight-GPU DGX-1. Existing work on GPU 1 and graphics contexts on GPU 0 are excluded. We test default mapping [2,3,4,5] and the previously surrogate-selected mapping [4,7,6,5]. The latter follows the earlier synthetic-traffic placement model; it is not an oracle optimum for Mixtral. Jobs check device availability before launch, but do not reserve the host or fabric.

All jobs use \texttt{NCCL\_IB\_DISABLE=1}, consistently with the preceding study after the default transport encountered an IB protection error. The retained local NCCL paths and software versions define the tested configuration. Results are conditional on it.

Inputs are actual WikiText-2-raw-v1 test tokens. The token stream, text hash, dataset fingerprint, tokenizer revision, and deterministic offsets are saved. Each rank processes batch size one, at 128, 512, or 1024 tokens. Five input trials are matched across methods. Method order is randomized within each matched input block, and block order is shuffled. Placement jobs run sequentially, leaving possible time/background confounding in their comparison.

\section{Measurements and correctness}
Prefill timing starts with input IDs on GPU and ends when the full-model logits have completed. It includes trained routing, metadata, planning, activation allocation/packing, dispatch, expert compute, combine, attention, and output computation. Model loading, tokenization, verification, and separate instrumented passes are excluded. Each condition has three timed repetitions after an untimed verified warmup. The maximum rank wall-clock sample determines aggregate prompt tokens/s, counting four times the per-rank prompt length.

Autoregressive decoding is a separate measurement with a real KV cache and 128-token prompts. Three distinct input trials use exactly 32 incremental greedy calls per timed sequence with no early stopping. Prefill and its first-token prediction are excluded. Generated tokens/s counts the 32 further predictions per rank. It is not interchangeable with prompt tokens/s. One timed sequence is recorded per input/method.

Correctness has three levels. First, separate tiny-model tests compare uneven, hotspot, and empty-source traffic against unmodified HF computations, including complete-model loading and cached continuation. Second, actual pretrained hidden states at layers 0, 15, and 31 are checked on all four ranks against Hugging Face's unmodified complete eight-expert MoE forward. Temporary remote experts are loaded only for this untimed reference. Third, full-model logits are compared across transports, and greedy decode sequences must match NCCL exactly. Acceptance thresholds for the independent layer checks are relative L2 and normalized maximum errors below 1\%; full-model transport checks require relative logits L2 below 1\% and argmax agreement above 99\% on every rank. Actual errors are retained.

Separate profiled passes synchronize phase boundaries to record dispatch, combine, metadata, decision, and expert times plus actual traffic matrices. These instrumented durations are not used as throughput samples. Per-layer maximum-rank times can illuminate communication costs but are not a precise additive decomposition of the uninstrumented total. Effective payload bytes/time is not physical link utilization.

\section{Measured results}
\begin{table*}[t]
\centering\small
\begin{tabular}{lll lrr}\hline
Placement & Phase & Prompt tokens/GPU & Method & Latency (ms) & Aggregate tokens/s\\\hline
'''+ '\n'.join(rows)+r'''
\hline\end{tabular}
\caption{Actual pretrained-model measurements. Each value is the median of input-trial medians. Prefill tokens/s counts input tokens; decode tokens/s counts autoregressively generated tokens. Decode latency is the complete 32-call sequence. The 512-token prefill results are retained in the accompanying CSV and report.}
\label{tab:throughput}
\end{table*}

\begin{figure*}[t]
\centering\includegraphics[width=.98\textwidth]{trained-throughput.pdf}
\caption{Full pretrained Mixtral prompt processing and cached autoregressive decoding on four V100s. These are separate phases with different token-count definitions.}
\end{figure*}

Table~\ref{tab:throughput} reports measured latency and throughput rather than inferred speed from a transfer-cost model. Evaluate placement using the same communication method and input condition. Evaluate scheduling using the same static mapping. Speedup tables use matched input-trial time ratios, with 5000-draw percentile bootstrap intervals. They characterize sampled inputs within these jobs and do not establish independent-day reproducibility or broad statistical significance.

\begin{table}[t]
\centering\small
\begin{tabular}{llrr}\hline
Placement & Method & Dispatch ms & Combine ms\\\hline
'''+ '\n'.join(profile_rows)+r'''
\hline\end{tabular}
\caption{Separate instrumented communication passes at 1024 prompt tokens/GPU. Values sum maximum-rank phase time across 32 layers. They include each method's communication and stage fences but report planning separately in the raw tables.}
\end{table}

\begin{figure*}[t]
\centering\includegraphics[width=.98\textwidth]{trained-communication.pdf}
\caption{Dispatch plus combine under actual pretrained top-2 routing, by layer. Profiling runs are separate from throughput measurements.}
\end{figure*}

\section{Limits and interpretation}
The results establish performance of this actual pretrained-model execution, not a tuned vLLM or DeepSpeed serving deployment. The runtime uses ordinary PyTorch operations and application stage fences, so overhead can dominate differences between matching heuristics. A negative comparison with NCCL does not establish that all possible topology-aware runtimes lose. It establishes what this implementation achieved under controlled, matched conditions.

The tested batch size and contexts do not characterize every serving workload, training, or long-context behavior. Greedy fixed-length decoding excludes sampling, request scheduling, user concurrency, and variable stopping times. Only four-GPU full-precision inference is measured. Host sharing and sequential placement jobs limit causal attribution of placement differences. Hardware utilization counters and independent-day repeats are not collected. Learned policies, migration, and explicit relays remain optional, unimplemented extensions.

\section{Reproducible artifacts}
The accompanying \texttt{REPORT.md}, CSV tables, and JSON files retain checkpoint identity, raw timing samples, trained routing matrices, verification metrics, generated continuations, software versions, and settings. Source in \texttt{experiments/mixtral} includes the downloader, input preparation, runtime, correctness tests, launcher, and analysis. The checkpoint itself is retrieved from Hugging Face and is not included in the experiment-results archive.

\begin{thebibliography}{9}
\bibitem{mixtral} A. Q. Jiang et al., ``Mixtral of Experts,'' arXiv:2401.04088, 2024. \url{https://arxiv.org/abs/2401.04088}.
\bibitem{hf} Hugging Face, ``Transformers Mixtral implementation,'' version 4.46.3. \url{https://github.com/huggingface/transformers}.
\bibitem{fast} Y. Lei et al., ``FAST: An Efficient Scheduler for All-to-All GPU Communication,'' arXiv:2505.09764, 2025.
\end{thebibliography}
\end{document}
'''
(OUT/'pretrained-results.tex').write_text(tex)
print('Wrote pretrained-results.tex from completed measurements')
