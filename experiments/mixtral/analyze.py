"""Measured pretrained Mixtral throughput, communication, routing, and checks."""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/results/mixtral'
files=sorted(OUT.glob('trained-*.json'))
assert files,'No trained model results exist'
data={p.stem:json.loads(p.read_text()) for p in files}
assert all(d.get('status')=='complete' and d['trained'] for d in data.values()),'Incomplete pretrained jobs'
rows=[];summary=[];profile_rows=[]
for label,d in data.items():
    for r in d['results']:
        assert r['verified']
        row=dict(run=label,mapping=','.join(map(str,d['mapping'])),phase=r['phase'],trial=r['trial'],method=r['method'],context=r.get('sequence_length',r.get('prompt_length')),
                 median_ms=st.median(r['samples_ms']),median_tokens_s=st.median(r['throughput_samples_tokens_s']),tokens_kind='processed prompt tokens' if r['phase']=='prefill' else 'autoregressively generated tokens',
                 nll=r.get('wikitext_mean_nll',''),peak_allocated_gib=r.get('peak_allocated_gib',''))
        rows.append(row)
    for phase in ('prefill','decode'):
        for length in sorted({r['context'] for r in rows if r['run']==label and r['phase']==phase}):
            for method in ('nccl','birkhoff','topology'):
                selected=[r for r in rows if r['run']==label and r['phase']==phase and r['context']==length and r['method']==method]
                summary.append(dict(run=label,phase=phase,context=length,method=method,median_ms=st.median(r['median_ms'] for r in selected),median_tokens_s=st.median(r['median_tokens_s'] for r in selected),trials=len(selected)))
    for profile in d['profiles']:
        for layer in range(32):
            traces=[next(t for t in rank_traces if t['layer']==layer) for rank_traces in profile['traces_by_rank']]
            t=traces[0]
            global_counts=[sum(r[e] for r in t['expert_counts']) for e in range(8)]
            dispatch_us=max(r['dispatch']['communication_us'] for r in traces)
            combine_us=max(r['combine']['communication_us'] for r in traces)
            remote_bytes=sum(t['dispatch_bytes'][i][j] for i in range(4) for j in range(4) if i!=j)
            profile_rows.append(dict(run=label,context=profile['sequence_length'],method=profile['method'],layer=layer,
               dispatch_us=dispatch_us,combine_us=combine_us,remote_dispatch_bytes=remote_bytes,remote_combine_bytes=remote_bytes,
               metadata_us=max(r['metadata_us'] for r in traces),expert_us=max(r['expert_us'] for r in traces),
               dispatch_decision_us=max(r['dispatch']['decision_us'] for r in traces),combine_decision_us=max(r['combine']['decision_us'] for r in traces),
               expert_max_over_mean=max(global_counts)/st.mean(global_counts),dispatch_remote_GBps=remote_bytes/(dispatch_us*1000),combine_remote_GBps=remote_bytes/(combine_us*1000)))
for name,values in [('measurements',rows),('summary',summary),('layer-communication',profile_rows)]:
    with (OUT/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)

# Matched input-trial speed ratios; bootstrap trials, not repetitions.
comparisons=[]
for label in data:
    lookup={(r['phase'],r['context'],r['trial'],r['method']):r for r in rows if r['run']==label}
    for phase in ('prefill','decode'):
        for length in sorted({r['context'] for r in rows if r['run']==label and r['phase']==phase}):
            for method in ('birkhoff','topology'):
                values=[lookup[phase,length,trial,'nccl']['median_ms']/r['median_ms'] for (ph,ctx,trial,m),r in lookup.items() if ph==phase and ctx==length and m==method]
                ratio=math.exp(st.mean(map(math.log,values)))
                rng=np.random.default_rng(2026);boot=np.sort(np.exp(np.mean(np.log(rng.choice(values,size=(5000,len(values)),replace=True)),axis=1)))
                comparisons.append(dict(run=label,phase=phase,context=length,candidate=method,reference='nccl',geomean_speedup=ratio,ci_low=float(boot[125]),ci_high=float(boot[4874]),trials=len(values)))
with (OUT/'speedups.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)

fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for label in data:
    for method in ('nccl','birkhoff','topology'):
        selected=sorted([r for r in summary if r['run']==label and r['phase']=='prefill' and r['method']==method],key=lambda r:r['context'])
        axes[0].plot([r['context'] for r in selected],[r['median_tokens_s'] for r in selected],marker='o',label=f'{label.removeprefix("trained-")} / {method}')
axes[0].set(xlabel='Prompt tokens per GPU',ylabel='Prompt tokens/s',title='Mixtral full-model prefill')
axes[0].grid(alpha=.2);axes[0].legend(fontsize=7)
labels=list(data)
for k,method in enumerate(('nccl','birkhoff','topology')):
    values=[next(r['median_tokens_s'] for r in summary if r['run']==label and r['phase']=='decode' and r['method']==method) for label in labels]
    axes[1].bar(np.arange(len(labels))+(k-1)*.23,values,width=.23,label=method)
axes[1].set(xticks=range(len(labels)),xticklabels=[v.removeprefix('trained-') for v in labels],ylabel='Generated tokens/s',title='Cached decoding: 128-token prompts, 32 steps')
axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'trained-throughput.png',dpi=180);fig.savefig(OUT/'trained-throughput.pdf');plt.close(fig)
fig,axes=plt.subplots(1,len(data),figsize=(6*len(data),4),squeeze=False)
for ax,(label,d) in zip(axes[0],data.items()):
    for method in ('nccl','birkhoff','topology'):
        selected=[r for r in profile_rows if r['run']==label and r['context']==1024 and r['method']==method]
        ax.plot([r['layer'] for r in selected],[(r['dispatch_us']+r['combine_us'])/1000 for r in selected],label=method)
    ax.set(xlabel='Mixtral layer',ylabel='Dispatch + combine time (ms)',title=label);ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'trained-communication.png',dpi=180);fig.savefig(OUT/'trained-communication.pdf');plt.close(fig)
lines=['# Pretrained Mixtral 8x7B: measured experimental results','',
'## What actually ran','',
'This experiment loads the actual `mistralai/Mixtral-8x7B-v0.1` checkpoint, pinned to revision `fc7ac94680e38d7348cfa806e51218e6273104b0`. It executes all 32 layers with the pretrained router and all eight pretrained experts per layer. The original top-2 routing rule is retained. Checkpoint BF16 tensors are converted to FP16 for the V100s; there is no quantization, runtime CPU offload, weight training, or expert substitution.','',
'Four V100-SXM2-32GB GPUs are used per process group. Each rank holds two experts per layer; attention, router, normalization, embedding, and LM head are replicated. Different ranks process different input text. Real token activations travel through NCCL dispatch/combine; this is expert parallelism, not automatic whole-layer placement.','',
'WikiText-2-raw-v1 test text supplies the inputs. The saved token stream, dataset fingerprint, text hash, and tokenizer revision identify the workload. Batch size is one sequence per rank; prompt lengths are 128, 512, and 1024. Five distinct input trials are matched across methods. Each prefill condition has three timed full-model calls following untimed verification/warmup. The maximum rank wall-clock time, from input IDs already resident on GPU through completion of all logits, is used to compute aggregate prompt tokens/s. Tokenization, model loading, and separate profiling passes are excluded.','',
'Autoregressive decoding uses the real KV cache, a 128-token WikiText prompt per GPU, greedy token selection, and exactly 32 incremental calls after prefill, with no early EOS termination. Three distinct input trials are matched across methods. Prefill and its first-token prediction are excluded from the decode timer; generated tokens/s counts the 32 further predictions per rank. These rates are distinct from prompt tokens/s. One timed decode sequence is saved per trial/method. No training throughput or serving latency under concurrent users is claimed.','',
'## Measured latency and throughput','',
'Numbers are medians over input-trial medians. Throughput sums tokens across four ranks; it is not per-GPU throughput.','',
'| Mapping | Phase | Prompt tokens/GPU | Method | Latency ms | Tokens/s |','|---|---|---|---|---|---|']
for r in summary:lines.append(f'| {r["run"]} | {r["phase"]} | {r["context"]} | {r["method"]} | {r["median_ms"]:.2f} | {r["median_tokens_s"]:.1f} |')
lines+=['','![Pretrained throughput](trained-throughput.png)','','## Measured communication','',
'Layer profiles are separate instrumented full-model passes. They synchronize around phases and are not included in throughput samples. layer-communication.csv reports maximum-rank dispatch, combine, metadata, expert compute, and decision times, actual off-diagonal payload bytes, achieved aggregate payload bandwidth, and expert load skew. Hardware link counters are not collected; achieved bytes/time is not physical link utilization.','',
'![Trained routing communication](trained-communication.png)','','## Correctness and controls','']
for label,d in data.items():
    independent=[c for v in d['verification'] if v['kind']=='independent_HF_MoE_layers' for rank_checks in v['by_rank'] for c in rank_checks]
    transports=[v for v in d['verification'] if v['kind']=='full_model_transport']
    assert len(independent)==12 and all(c['passed'] for c in independent)
    assert all(v['passed'] for v in transports)
    lines.append(f'- {label}, physical GPUs {d["mapping"]}: every expected local/replicated parameter was loaded from the checkpoint; {d["loading"][0]["parameters_on_rank"]:,} parameters/rank. Unmodified HF MoE forwards checked layers 0, 15, 31 on all four ranks (12 passing checks). Every full-model transport comparison passed; greedy decoding sequences matched NCCL exactly across methods. Loading allocated {d["loading"][0]["allocated_gib"]:.2f} GiB/rank before runtime buffers.')
lines+=['',
'The independent layer reference temporarily loads the six remote experts and uses Hugging Face’s unmodified MixtralSparseMoeBlock on the actual pretrained hidden states. The acceptance bounds are relative L2 and maximum error normalized by reference amplitude below 1%; actual errors are saved by rank. Full-model cross-transport comparisons require relative logits L2 error below 1% and tokenwise argmax agreement above 99% on every rank. Saved full-model diagnostic error fields are rank 0; passing flags require all four ranks.','',
'The NCCL baseline is variable-split all_to_all_single. Birkhoff staging and topology-aware staging use exactly the same trained experts, inputs, payload dtype, and routing. Staged methods charge application stage fences and Python scheduling to end-to-end timing. The topology heuristic uses the earlier measured pair-cost model, with byte scaling adjusted for FP16. NCCL_IB_DISABLE=1 is applied consistently because the prior default transport encountered an IB protection error.','',
'The best mapping was selected by the earlier synthetic-traffic surrogate placement search; it is not an empirically optimal placement for Mixtral. The default mapping is [2,3,4,5]; the selected mapping is [4,7,6,5]. Conditions use randomized method order within matched input blocks. Placement process groups run sequentially on a shared machine, so placement differences can be confounded by time and background activity.','',
'## Interpretation and scope','',
'Use the measured latency and tokens/s above to judge performance. Model-cost prediction accuracy is a supporting diagnostic only. speedups.csv gives matched-input time ratios and 95% percentile bootstrap intervals over input trials (5,000 draws). These intervals describe the sampled inputs within these jobs, not independent-day reproducibility. Five prefill trials and three decode trials do not support a broad significance claim.','',
'This is pretrained-model inference with a custom reference PyTorch expert-parallel runtime. It is not a tuned vLLM/DeepSpeed serving deployment, model fine-tuning, or a replacement for serving-system benchmarks. The original proposal’s optional learned policy, expert migration, and relays are not implemented. Three-GPU full-precision inference has not been measured; all results here use four GPUs.','',
'## Artifacts and reproduction','',
'- `trained-best.json`, `trained-default.json`: exact checkpoint identity, software versions, raw samples, trained routing traces, verification metrics, decoded continuations, and runtime settings.','- `measurements.csv`, `summary.csv`, `speedups.csv`: latency/throughput tables and matched-trial comparisons.','- `layer-communication.csv`: phase times, actual bytes, and expert skew.','- `checkpoint.json`, `input-tokens.json`: model and workload provenance.','- Source and launch instructions: `../../mixtral/README.md`.','',
'References: [official checkpoint](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1), [Mixtral architecture paper](https://arxiv.org/abs/2401.04088), [Transformers 4.46.3 implementation](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/mixtral/modeling_mixtral.py).','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
(OUT/'source-sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'experiments/mixtral').glob('*.py')},indent=2)+'\n')
print(f'Analyzed {len(rows)} actual pretrained-model timing conditions and {len(profile_rows)} instrumented layer/rank-max summaries.')
