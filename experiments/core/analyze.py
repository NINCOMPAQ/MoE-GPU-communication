"""Generate auditable tables, bootstrap intervals, figures, and report."""
import csv
import hashlib
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'experiments/results/full'

def geo(values): return math.exp(st.mean(math.log(x) for x in values))

def interval(values):
    rng = np.random.default_rng(612)
    samples = np.sort(np.exp(np.mean(np.log(rng.choice(values,size=(3000,len(values)),replace=True)),axis=1)))
    return float(samples[75]),float(samples[2924])

records = []; datasets = {}
for path in sorted(OUT.glob('evaluation-*.json')):
    data = json.loads(path.read_text()); datasets[path.stem] = data
    for row in data['results']:
        records.append(dict(dataset=path.stem,mapping=','.join(map(str,data['mapping'])),n=len(data['mapping']),**{k:row[k] for k in ['trial','seed','pattern','elements_per_rank','method','median_us','dynamic_median_us','decision_median_us','remote_bytes','stages','verified']}))
with (OUT/'measurements.csv').open('w') as f:
    writer = csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
comparisons = []
for name,data in datasets.items():
    lookup = {(r['trial'],r['pattern'],r['elements_per_rank'],r['method']):r for r in data['results']}
    for pattern in sorted({r['pattern'] for r in data['results']}):
        for size in sorted({r['elements_per_rank'] for r in data['results']}):
            for candidate,reference in [('topology','nccl'),('topology','birkhoff'),('birkhoff','nccl'),('topology','topology_no_contention')]:
                for metric in ['median_us','dynamic_median_us']:
                    ratios = [lookup[trial,pattern,size,reference][metric]/lookup[trial,pattern,size,candidate][metric] for trial in range(5) if (trial,pattern,size,candidate) in lookup and (trial,pattern,size,reference) in lookup]
                    if not ratios: continue
                    lo,hi = interval(ratios)
                    comparisons.append(dict(dataset=name,n=len(data['mapping']),pattern=pattern,bytes_per_rank=size*4,candidate=candidate,reference=reference,metric=metric,speedup=geo(ratios),ci_low=lo,ci_high=hi,trials=len(ratios)))
with (OUT/'speedups.csv').open('w') as f:
    writer = csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
model = json.loads((OUT/'model.json').read_text())
gpus = sorted({int(k.split(',')[0]) for k in model['pairs']})
bw = np.full((len(gpus),len(gpus)),np.nan)
for i,u in enumerate(gpus):
    for j,v in enumerate(gpus):
        if i!=j:
            rows = model['pairs'][f'{u},{v}']['measurements']
            large = [size/(us*1000) for size,us in rows if size==16777216]
            bw[i,j] = st.median(large)
fig,ax = plt.subplots(figsize=(6,5));im = ax.imshow(bw,cmap='viridis');fig.colorbar(im,ax=ax,label='16 MiB effective GB/s')
ax.set(xticks=range(len(gpus)),xticklabels=gpus,yticks=range(len(gpus)),yticklabels=gpus,xlabel='Destination GPU',ylabel='Source GPU',title='Directed isolated NCCL P2P')
for i in range(len(gpus)):
    for j in range(len(gpus)):
        if i!=j: ax.text(j,i,f'{bw[i,j]:.1f}',ha='center',va='center',color='white',fontsize=8)
fig.tight_layout();fig.savefig(OUT/'pair-bandwidth.png',dpi=180);fig.savefig(OUT/'pair-bandwidth.pdf');plt.close(fig)
# Scheduling figure uses largest payload, every selected mapping, matched traffic trials.
fig,axes = plt.subplots(1,2,figsize=(13,5),sharey=True)
for ax,n in zip(axes,(3,4)):
    chosen = [r for r in comparisons if r['n']==n and r['candidate']=='topology' and r['reference']=='nccl' and r['metric']=='dynamic_median_us' and r['bytes_per_rank']==16777216]
    labels = sorted({r['dataset'] for r in chosen})
    patterns = ['balanced','hotspot_4','hotspot_16','zipf','random','sparse']
    for k,label in enumerate(labels):
        rows = [next(r for r in chosen if r['dataset']==label and r['pattern']==p) for p in patterns]
        x = np.arange(len(patterns))+(k-(len(labels)-1)/2)*.18
        y = [r['speedup'] for r in rows]
        ax.errorbar(x,y,yerr=[[r['speedup']-r['ci_low'] for r in rows],[r['ci_high']-r['speedup'] for r in rows]],fmt='o',capsize=2,label=label.replace(f'evaluation-{n}-',''))
    ax.axhline(1,color='black',lw=1);ax.set(xticks=range(len(patterns)),xticklabels=patterns,title=f'{n} ranks; 16 MiB/source',ylabel='NCCL time / topology time (dynamic path)')
    ax.tick_params(axis='x',rotation=35);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'scheduling-speedup.png',dpi=180);fig.savefig(OUT/'scheduling-speedup.pdf');plt.close(fig)
# Placement summary is NCCL only; scheduling is not mixed into placement claim.
placements = []
for n in (3,4):
    default = datasets[f'evaluation-{n}-default']
    ref = {(r['trial'],r['pattern'],r['elements_per_rank']):r for r in default['results'] if r['method']=='nccl'}
    for name,data in datasets.items():
        if len(data['mapping']) != n: continue
        rs = [ref[r['trial'],r['pattern'],r['elements_per_rank']]['median_us']/r['median_us'] for r in data['results'] if r['method']=='nccl']
        placements.append(dict(n=n,dataset=name,mapping=data['mapping'],geomean_speedup_vs_default=geo(rs)))
(OUT/'placement-summary.json').write_text(json.dumps(placements,indent=2)+'\n')
lines = ['# DGX-1 topology-aware MoE communication study','',
'## Scope and environment','',
'This run implements the proposal’s core standalone communication study. Six initially idle GPUs (2–7) formed the candidate pool. Each job used three or four GPUs, sequentially. GPU 1 was already occupied and GPU 0 hosted graphics contexts, so neither was included. The mapping search therefore covered P(6,3)=120 and P(6,4)=360 mappings rather than P(8,4). Results are conditional on this pool and shared-host activity.','',
'PyTorch/NCCL versions are embedded in each raw JSON and dependencies are frozen in requirements-lock.txt. NCCL_IB_DISABLE=1 was set for all full-study jobs after the default transport hit an InfiniBand local protection error; the failed log is retained. Conclusions concern this transport configuration.','',
'## Methods','',
'Calibration measured six message sizes (1 KiB–16 MiB), all 30 directed pairs, and selected concurrent full one-to-one permutations. Three four-GPU calibration jobs produced 297 conditions, with 20 timed repetitions following four warmups. Pair costs are nonnegative linear latency/byte fits. Concurrency inflation is the median measured/predicted ratio for a calibrated physical edge set, floored at one. Unseen edge sets use one. The model omits detailed shared-route topology and size-dependent contention.','',
'The NCCL baseline uses variable split all_to_all_single. The FAST-inspired baseline pads remote integer demand to equal row/column totals and decomposes it into Birkhoff matchings, transmitting real bytes only. It is not a reproduction of FAST’s complete two-tier implementation. The proposed heuristic greedily packs full edges using predicted pair durations and measured concurrent-stage inflation, then selects the lower-model-cost candidate between that schedule and Birkhoff. It preserves direct endpoint transfers and uses no relays.','',
'All staged methods use a charged global barrier between stages, including idle ranks, to enforce the stage semantics. This Python implementation and the extra NCCL launches/fences impose material overhead. NCCL is allowed its own internal communication strategy. A separate dynamic-path measurement includes traffic-row all_gather, CPU materialization, planning, and execution for every method. The communication-only measurement precomputes stages. Decision time is also recorded. Preallocated payload buffer setup is excluded for all methods.','',
'Placement minimizes the sum of fitted directed costs on the average of six synthetic patterns and ten training seeds (0–9). The heuristic greedily maps the most communicating ranks. This follows the NVTAGS placement principle but is not NVTAGS. The exhaustive placement is optimal for this surrogate objective only, not an empirical runtime oracle. Test seeds 1000–1004 are disjoint from placement seeds.','',
'Evaluation randomizes the order of method/pattern/size/seed conditions within each process group. Six patterns are balanced, 4x and 16x destination hotspots, Zipf exponent 1.5 with source-specific shuffled preferences, exponential random skew, and sparse cyclic traffic. Total source volume is fixed, includes self traffic, and spans 16 KiB, 1 MiB, 16 MiB. Source identity/destination payloads are checked for every condition. Each of five traffic seeds has 20 timed communication samples and 10 dynamic samples after warmup. Maximum rank completion is reduced after timing; host dispatch and synchronization are included.','',
'## Results','',f'{len(records)} evaluated conditions were saved; all verified: {all(r["verified"] for r in records)}. Raw samples are in evaluation-*.json. Tables: measurements.csv and speedups.csv.','',
'| Ranks | Placement | Physical mapping | NCCL geomean speedup vs default |','|---|---|---|---|']
for row in placements: lines.append(f'| {row["n"]} | {row["dataset"].split("-",2)[2]} | {row["mapping"]} | {row["geomean_speedup_vs_default"]:.3f}x |')
lines += ['', 'Placement aggregate weights each pattern/size/seed equally; speedups below one are regressions. It does not establish that the modeled optimum is the runtime optimum.','',
'| Ranks | Placement | Topology / NCCL benefit, dynamic path | Topology / Birkhoff benefit, dynamic path | Median topology decision time |','|---|---|---|---|---|']
for name,data in datasets.items():
    ratios = {}
    lookup = {(r['trial'],r['pattern'],r['elements_per_rank'],r['method']):r for r in data['results']}
    for reference in ['nccl','birkhoff']:
        vals = [lookup[r['trial'],r['pattern'],r['elements_per_rank'],reference]['dynamic_median_us']/r['dynamic_median_us'] for r in data['results'] if r['method']=='topology']
        ratios[reference]=geo(vals)
    decision = st.median(r['decision_median_us'] for r in data['results'] if r['method']=='topology')
    lines.append(f'| {len(data["mapping"])} | {name.split("-",2)[2]} | {ratios["nccl"]:.3f}x | {ratios["birkhoff"]:.3f}x | {decision:.1f} us |')
lines += ['', 'A benefit ratio above one means topology scheduling is faster. The aggregate ratios above weight each pattern/size/seed equally. Per-condition 95% percentile bootstrap intervals in speedups.csv resample five matched traffic-seed ratios (3,000 draws). These characterize variation across the sampled seeds within a process group; they are not independent-job or across-day confidence intervals. No multiple-comparison correction or significance claim is made.','',
'![Pair bandwidth](pair-bandwidth.png)','', '![Dynamic scheduling comparison](scheduling-speedup.png)','',
'## Interpretation and limits','',
'A completed core study does not require the proposed heuristic to outperform NCCL. Assess its benefit using the measured dynamic path, not just fitted schedule costs or precomputed execution. If staging loses, this implementation does not support a speedup claim. Separating a better scheduler from Python overhead would require a lower-level implementation and another experiment.','',
'The fitted calibration data are in-sample; an additional held-out-size validation is reported below. Selected mappings are empirically tested, not every candidate mapping. Timing on a shared machine does not measure per-link utilization, reserve the fabric, or isolate background activity. Aggregate remote bytes/time can be derived from measurements.csv; it is not physical link bandwidth. No claim of V100 peak bandwidth or complete hardware saturation is made.','',
'The learned-policy extension is reported separately in ../rl/REPORT.md using actual pretrained Mixtral routing. Dynamic expert migration and multi-hop forwarding remain stretch goals and are not implemented.','',
'## References','',
'- FAST source consulted for the decomposition principle: https://arxiv.org/html/2505.09764v2','- PyTorch communication API: https://docs.pytorch.org/docs/stable/distributed.html','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
manifest = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'experiments/core').glob('*.py')}
(OUT/'source-sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(f'Analyzed {len(records)} conditions; wrote report, CSV tables, PNG/PDF figures.')
