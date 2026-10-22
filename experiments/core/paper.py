"""Render an evidence-based LaTeX results report from saved measurements."""
import json
import math
import statistics as st
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'results/full'

def geo(x):return math.exp(st.mean(map(math.log,x)))
rows=[]
for p in sorted(OUT.glob('evaluation-*.json')):
    d=json.loads(p.read_text()); lookup={(r['trial'],r['pattern'],r['elements_per_rank'],r['method']):r for r in d['results']}
    candidate=[r for r in d['results'] if r['method']=='topology']
    speedups={ref:geo([lookup[r['trial'],r['pattern'],r['elements_per_rank'],ref]['dynamic_median_us']/r['dynamic_median_us'] for r in candidate]) for ref in ['nccl','birkhoff']}
    decision=st.median(r['decision_median_us'] for r in candidate)
    rows.append(f"{len(d['mapping'])} & {p.stem.split('-',2)[2]} & {speedups['nccl']:.3f} & {speedups['birkhoff']:.3f} & {decision:.0f} \\\\")
tex=r'''\documentclass[10pt,twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{graphicx,amsmath,url}
\title{Topology-Aware Scheduling for Dynamic MoE Communication on a DGX-1: Experimental Results}
\author{Research project experiment report}
\date{October 22, 2026}
\begin{document}
\maketitle
\begin{abstract}
We evaluate direct endpoint All-to-All(v) scheduling on an asymmetric V100 DGX-1 using three or four GPUs per job. The study calibrates all directed pairs within a six-GPU available pool, searches static mappings, and compares NCCL with FAST-inspired Birkhoff staging and a topology-aware heuristic. All 1,890 main evaluation conditions pass payload verification. The Python topology heuristic provides modest improvements over Birkhoff staging on the tested three-rank placements but loses to NCCL after online metadata, planning, and stage synchronization costs are included. These measurements support a negative result for this implementation; they do not establish that topology awareness is ineffective in a lower-level runtime.
\end{abstract}
\section{Question and scope}
The proposal asks whether lightweight online communication scheduling can exploit heterogeneous intra-server links while preserving low decision overhead. The core deliverables are characterization, two staged schedulers, and measurement; a speedup is not a prerequisite for a valid experimental result. Learned state adaptation, expert migration, and explicit relays are optional and are not implemented.

The eight-GPU DGX-1 has V100-SXM2-32GB devices with NV1, NV2, and system paths. GPU 1 was occupied and GPU 0 hosted graphics contexts. We restrict the candidate pool to GPUs 2--7, and every job uses at most four GPUs. Exhaustive placement therefore searches $P(6,3)=120$ and $P(6,4)=360$ injective mappings. Results do not cover all eight-GPU mappings.

\section{Implementation}
The baseline is PyTorch NCCL \texttt{all\_to\_all\_single} with variable splits. The FAST-inspired baseline pads the integer remote-demand matrix until row and column totals agree, then repeatedly subtracts a positive permutation matching. Dummy traffic is discarded and actual transfers may be split. It implements the matching principle, not FAST's complete two-tier runtime~\cite{fast}.

For each directed physical pair, we fit
\[ d_{uv}(x)=\max(0,\alpha_{uv})+x\max(0,\beta_{uv}), \]
using host-completion measurements. The topology heuristic greedily selects full-edge one-to-one matchings that maximize the sum of predicted edge durations divided by predicted stage duration. Selected concurrent-transfer measurements supply stage inflation factors for known physical edge sets. It compares this candidate with Birkhoff staging and keeps the lower predicted-cost schedule. No custom forwarding is used.

Each staged transfer uses grouped NCCL point-to-point operations. A charged global barrier enforces each stage boundary, including idle ranks. All schedules conserve off-diagonal bytes and allow at most one send and one receive per rank in a stage. More than 1,200 randomized, skewed, sparse, zero-demand, and asymmetric matrix tests check these properties. Each GPU condition additionally verifies its payload.

Placement minimizes summed pair costs on an average matrix from mixed synthetic patterns using seeds 0--9. A greedy affinity heuristic follows the general topology-aware placement principle but does not run NVTAGS. The exhaustive solution is optimal only for this surrogate objective, not necessarily for measured collective completion.

\section{Experimental design}
Three calibration jobs cover all 30 directed pairs in the candidate pool, six sizes from 1~KiB to 16~MiB, and selected concurrent permutations. There are 297 calibration conditions, each with four warmups and 20 timed repetitions. All pass payload checks. Pairwise latency/bandwidth fits are approximate and do not explicitly identify physical shared routes.

Default transport calibration encountered an InfiniBand protection error. We preserve its log and set \texttt{NCCL\_IB\_DISABLE=1} consistently for every full-study job. This avoids the failed transport while retaining NCCL's local-device paths. Conclusions are conditional on this software and transport configuration. Exact PyTorch, CUDA, NCCL, and Python package versions are saved with the data.

Evaluation covers balanced traffic, destination hotspot weights 4 and 16, Zipf exponent 1.5, exponential random weights, and sparse cyclic transfers. Every source has a fixed total volume, including self traffic, at 16~KiB, 1~MiB, or 16~MiB. Five disjoint test seeds (1000--1004) vary traffic and hotspot location. Conditions are randomly ordered within each process group. Seven distinct placements are tested; the three-rank heuristic and exhaustive mappings coincide. There are $7\cdot5\cdot6\cdot3\cdot3=1890$ main conditions.

The communication measurement precomputes stages and times host dispatch through device completion. Each seed has 20 timed repetitions after warmup. A second dynamic-path measurement includes row all-gather, host matrix materialization, schedule construction, and execution, using ten repetitions. Both paths reduce aligned samples to maximum rank completion after timing. Traffic-row exchange is charged to all methods in the dynamic path. Payload allocation/setup is excluded consistently. Decision times are recorded separately.

The main CSV files contain per-condition statistics and raw JSON files retain samples. Percentile bootstrap intervals resample five matched traffic-seed ratios with 3,000 draws. They characterize these seeds within a job, not independent-day reproducibility. Additional fresh-process repeats, model validation, and ablations are reported separately in the accompanying report.

\section{Results}
\begin{table}[t]
\centering\scriptsize
\begin{tabular}{llrrr}
\hline
Ranks & Placement & vs NCCL & vs Birkhoff & Plan $\mu$s\\
\hline
'''+ '\n'.join(rows)+r'''
\hline
\end{tabular}
\caption{Geometric mean dynamic-path benefit of topology scheduling. Benefit is reference time divided by topology time; above one favors topology. Every pattern, size, and seed has equal weight.}
\label{tab:main}
\end{table}

Table~\ref{tab:main} shows that topology staging does not outperform NCCL in aggregate. Three-rank topology staging improves modestly over the uniform Birkhoff baseline, while four-rank results are mixed. Decision overhead increases substantially with the number of candidate permutations. Model-guided grouping does not compensate for the accumulated Python dispatch, point-to-point launch, and stage-fence costs in the NCCL comparison.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{pair-bandwidth.pdf}
\caption{Measured directed pair bandwidth at 16~MiB. Effective bandwidth includes host dispatch and device completion and is not physical per-link utilization.}
\end{figure}

\begin{figure*}[t]
\centering\includegraphics[width=0.95\textwidth]{scheduling-speedup.pdf}
\caption{Dynamic-path topology scheduling benefit relative to NCCL at 16~MiB per source, with matched-seed bootstrap intervals. Values below one indicate regression.}
\end{figure*}

Static placement is evaluated using NCCL alone so that scheduling effects do not contaminate placement comparisons. The accompanying placement table gives the measured benefit of default, greedy, modeled-best, and modeled-worst choices. A low modeled sum does not guarantee minimum collective makespan. Shared-host activity and run order can also affect differences between placement jobs.

\section{Threats to validity}
This is a single shared server, with neither exclusive fabric reservation nor independent-day replication. Only selected mappings are evaluated empirically. The baseline uses NCCL's internal strategy, while staged methods impose a globally synchronized application schedule. Their measured overhead is part of the implementation result and prevents attributing the full performance difference purely to topology decisions. The model's size-independent inflation factors cover selected edge sets and default to one elsewhere. No per-link hardware counters are collected; byte/time statistics must not be interpreted as physical utilization.

No learned-policy experiment is warranted solely by timing variance. A future state policy would need a measured, repeatable predictive signal and held-out improvements after its own overhead. Explicit relaying and moving expert state require separate correctness and cost studies. Optimizing the scheduler in C++/CUDA or avoiding costly global fences would require a new evaluation rather than retroactively changing this result.

\section{Conclusion}
The core experiments characterize the DGX-1 candidate pool and compare NCCL, Birkhoff staging, and topology-aware direct-transfer scheduling. All tested payloads are correct, but the proposed Python implementation fails to preserve the low overhead needed to beat NCCL. The strongest supported result is that topology-aware grouping can improve the uniform staged baseline in some settings, while stage and planning overhead dominate the end-to-end NCCL comparison. The data provide a reproducible negative-result study and a basis for a lower-level implementation.

\begin{thebibliography}{9}
\bibitem{fast} Y. Lei et al., ``FAST: An Efficient Scheduler for All-to-All GPU Communication,'' arXiv:2505.09764, version 2, 2025. \url{https://arxiv.org/abs/2505.09764}.
\bibitem{torch} PyTorch, ``Distributed communication package,'' \url{https://docs.pytorch.org/docs/stable/distributed.html}.
\end{thebibliography}
\end{document}
'''
extra = r'''\section{Supplementary checks}
The held-out-size sweep contains 36 directed pair and nine concurrent conditions on GPUs 2,3,4,5. Pair sizes are 32~KiB, 2~MiB, and 8~MiB; concurrent messages are 2~MiB. Median absolute relative prediction error is 5.6\% for pairs and 10.8\% for concurrent stages. These observations are not used to refit the model.

Contention ablation includes 360 conditions for each rank count, comparing the full heuristic with a version that ignores the measured inflation factors. The geometric mean dynamic benefit of including contention is 0.995 for three ranks and 1.001 for four ranks, giving no meaningful aggregate benefit in this sweep. Fresh-process default-placement repeats contain another 270 conditions per rank count. Topology/NCCL dynamic benefit is 0.581 for three ranks and 0.336 for four ranks, consistent with the original negative comparison.

Calibration, main evaluation, held-out validation, ablations, and repeats contain 3492 verified standalone communication conditions.

'''
tex = tex.replace(r'\section{Threats to validity}',extra+r'\section{Threats to validity}')
(OUT/'results-paper.tex').write_text(tex)
print('Wrote results-paper.tex')
