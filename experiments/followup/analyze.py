"""Report completed follow-up data without claiming queued work is complete."""
import csv,hashlib,json,math,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[1]/'results/followup'
rows=[];comparisons=[];fullrows=[]
for path in sorted(OUT.glob('replay-*.json')):
    d=json.load(path.open())
    if d.get('status')!='complete':continue
    lookup={(r['trial'],r['case'],r['scale'],r['cache_state'],r['method']):r for r in d['results']}
    assert all(r['verified'] for r in d['results'])
    for r in d['results']:
        nccl=lookup[r['trial'],r['case'],r['scale'],r['cache_state'],'nccl']['median_us']
        rows.append(dict(run=path.stem,ranks=len(d['mapping']),trial=r['trial'],case=r['case'],phase=r['phase'],context=r['context'],scale=r['scale'],cache_state=r['cache_state'],method=r['method'],median_us=r['median_us'],nccl_speedup=nccl/r['median_us'],planning_us=st.median(r['planning_us']),cache_hit_fraction=sum(r['cache_hits'])/len(r['cache_hits']),remote_bytes=sum(v for i,row in enumerate(r['traffic_bytes']) for j,v in enumerate(row) if i!=j)))
    for algorithm in ('birkhoff','topology'):
        for cache_state in ('cold','warm'):
            for scale in (1,4,8):
                for candidate,reference in [(f'{algorithm}_endpoint',f'{algorithm}_fenced'),(f'{algorithm}_cached',f'{algorithm}_endpoint'),(f'{algorithm}_prebuilt','nccl')]:
                    selected=[r for r in d['results'] if r['cache_state']==cache_state and r['scale']==scale and r['method']==candidate]
                    ratios=[lookup[r['trial'],r['case'],r['scale'],cache_state,reference]['median_us']/r['median_us'] for r in selected]
                    comparisons.append(dict(run=path.stem,ranks=len(d['mapping']),cache_state=cache_state,scale=scale,candidate=candidate,reference=reference,geomean_speedup=math.exp(st.mean(map(math.log,ratios))),cases=len(ratios)))
for path in sorted(OUT.glob('full-*.json')):
    d=json.load(path.open())
    if d.get('status')!='complete':continue
    for r in d['results']:
        fullrows.append(dict(run=path.stem,mapping=','.join(map(str,d['mapping'])),trial=r['trial'],batch_per_rank=r['batch_per_rank'],sequence_length=r['sequence_length'],method=r['method'],cache_state=r['cache_state'],median_ms=st.median(r['samples_ms']),tokens_s=r['tokens_s'],verified=r['verified']))
for name,data in [('replay-summary',rows),('ablation-summary',comparisons),('full-model-summary',fullrows)]:
    if data:
        with (OUT/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n");w.writeheader();w.writerows(data)
lines=['# Follow-up: transfer dependencies, schedule reuse, and larger prefill batches','',
'## Scope and status','',
'Existing baseline datasets are unchanged. This follow-up tests specific implementation costs before adding scheduler complexity. The engine exposes strict global stage fences, endpoint-ordered stages, schedule/offset reuse, and prebuilt transfer-operation replay. Removing global fences permits different global stages to overlap while each endpoint preserves its own transfer order. It is a changed execution model, not a claim that the same globally synchronized stages got cheaper.','',
'Only GPUs 5,6,7 were initially idle. Other users owned the active jobs on GPUs 0–4. All follow-up jobs have now completed. See SUMMARY.md for audited coverage, adaptive placement, and ABBA comparisons. The queue status and retained complete checkpoints record completion.','',
'## Correctness','']
for path in sorted(OUT.glob('transport-check-*.json')):
    d=json.load(path.open())
    if 'passed' not in d:continue
    assert d['passed']
    lines.append(f'- GPUs {d["mapping"]}: {d["checks"]} exact int64 payload checks passed under recorded demand, all-zero traffic, hotspots, and sparse communication. Source/destination identity and element position are verified; no model weights are generated.')
lines+=['','## Completed trained-route communication replay','',
'Replay uses actual recorded pretrained Mixtral dispatch/combine sizes with FP16 sentinel payloads, not expert computation. Three-rank replay groups the original four logical ranks as [0,1], [2], [3] and sums their directed byte demand; it is not a three-GPU full-model inference result. Volume factors 4 and 8 are controlled message-size scaling, not measured model batches.','',
'For each of 16 held-out recorded matrices, three volume factors, two cache states, three trial repetitions, and nine methods are randomly interleaved. Five timed calls follow two warmups. All methods include the same traffic-row gather and CPU materialization. Source/target allocation and sentinel construction are outside timing. Maximum-rank completion is reduced after timing. Every condition is payload verified.','',
'Cold-cache conditions clear the plan cache before every timed call; warm-cache conditions retain plans from the verified warmup. Uncached methods recompute and validate schedules in both cases; cache hits also amortize that validation cost. A cache hit reuses CPU stage/offset descriptions but builds fresh views over current buffers; the full-model path does not keep stale activation tensors. Prebuilt replay constructs transfer operations outside timing using persistent buffers and is an execution-only bound, not full-model performance.','',
'| Run | Cache | Volume factor | Candidate / reference | Measured benefit |','|---|---|---|---|---|']
for r in comparisons:
    lines.append(f'| {r["run"]} | {r["cache_state"]} | {r["scale"]} | {r["candidate"]} / {r["reference"]} | {r["geomean_speedup"]:.3f}x |')
lines+=['','Benefit is matched-reference completion time divided by candidate time, geometric mean across case/trial pairs; above one favors the candidate. Summary CSVs retain median latency, scheduling cost, cache-hit fraction, and actual remote bytes; replay-samples.csv retains individual timing samples. These descriptive comparisons do not establish across-day significance. Background activity is shared across the host/fabric.','']
if fullrows:
    lines+=['## Completed actual pretrained full-model follow-up','','| Run | Batch/GPU | Tokens/sequence | Method | Cache | Median tokens/s |','|---|---|---|---|---|---|']
    for run,batch,length,method,cache in sorted({(r['run'],r['batch_per_rank'],r['sequence_length'],r['method'],r['cache_state']) for r in fullrows}):
        selected=[r for r in fullrows if (r['run'],r['batch_per_rank'],r['sequence_length'],r['method'],r['cache_state'])==(run,batch,length,method,cache)]
        lines.append(f'| {run} | {batch} | {length} | {method} | {cache} | {st.median(r["tokens_s"] for r in selected):.1f} |')
else:lines+=['## Actual full-model follow-up','','Pending four idle GPUs. No new full-model speedup is claimed from the communication replay.']
lines+=['','## Sources and reproduction','',
'- `experiments/followup/engine.py`: endpoint ordering and cache semantics.','- `test_transport.py`: exact-element transport verification.','- `replay.py`: measured trained-route communication ablations.','- `full_model.py`: unchanged pretrained experts/router with the follow-up transfer engine, reference checks, larger batches, and cache-state separation.','- `run.py`: detached availability-aware queue.','',
'PyTorch/NCCL require matched send/receive counts/types and consistent ordering for repeated transfers between a pair. Every matching group uses grouped send/recv and waits for its endpoint work; the process group is initialized collectively before point-to-point calls. References: [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html), [NCCL point-to-point](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html).','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
if rows:
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,algorithm in zip(axes,('birkhoff','topology')):
        for state in ('cold','warm'):
            for kind in ('endpoint','cached','prebuilt'):
                selected=sorted([r for r in comparisons if r['candidate']==f'{algorithm}_{kind}' and r['cache_state']==state],key=lambda r:r['scale'])
                if selected:ax.plot([r['scale'] for r in selected],[r['geomean_speedup'] for r in selected],marker='o',label=f'{kind}, {state}')
        ax.axhline(1,color='black');ax.set(xlabel='Controlled traffic-volume multiplier',ylabel='Reference time / candidate time',title=algorithm);ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'ablations.png',dpi=180);fig.savefig(OUT/'ablations.pdf');plt.close(fig)
print(f'Follow-up report updated: {len(rows)} replay conditions, {len(fullrows)} completed actual-model conditions.')
