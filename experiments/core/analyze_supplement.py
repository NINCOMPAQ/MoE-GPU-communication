import json
import math
import statistics as st
from pathlib import Path
from scheduling import pair_cost, stage_cost
OUT=Path(__file__).resolve().parents[1]/'results/full'
model=json.loads((OUT/'model.json').read_text())
report=OUT/'REPORT.md'
lines=['','## Held-out cost-model validation','']
validation=json.loads((OUT/'validation.json').read_text())
errors={'pair':[],'concurrent':[]}
for r in validation['results']:
    if r['kind']=='pair':
        u,v,size=r['edges'][0]; predicted=pair_cost(model,u,v,size//4)
    else:
        mapping=validation['mapping']; indices={g:i for i,g in enumerate(mapping)}
        stage=[(indices[u],indices[v],size//4) for u,v,size in r['edges']]
        predicted=stage_cost(stage,mapping,model)
    errors[r['kind']].append(abs(predicted-r['median_us'])/r['median_us'])
for kind,values in errors.items():
    lines.append(f'- {kind}: {len(values)} held-out conditions, median absolute relative prediction error {st.median(values)*100:.1f}%, mean {st.mean(values)*100:.1f}%.')
lines+=['','These use held-out 32 KiB, 2 MiB, and 8 MiB pair messages and 2 MiB concurrent messages on GPUs 2,3,4,5. They were not refitted into the model and cover a subset of pairs.','',
'## Contention ablation and fresh-process repeat','',
'| Ranks | Comparison | Geomean dynamic-path speedup |','|---|---|---|']
summary=[]
for n in (3,4):
    data=json.loads((OUT/f'ablation-{n}.json').read_text())
    lookup={(r['trial'],r['pattern'],r['elements_per_rank'],r['method']):r for r in data['results']}
    values=[lookup[r['trial'],r['pattern'],r['elements_per_rank'],'topology_no_contention']['dynamic_median_us']/r['dynamic_median_us'] for r in data['results'] if r['method']=='topology']
    ratio=math.exp(st.mean(map(math.log,values)))
    lines.append(f'| {n} | With contention / without contention benefit | {ratio:.3f}x |')
    original=json.loads((OUT/f'evaluation-{n}-default.json').read_text())
    repeated=json.loads((OUT/f'repeat-{n}.json').read_text())
    for label,d in [('original',original),('fresh process',repeated)]:
        look={(r['trial'],r['pattern'],r['elements_per_rank'],r['method']):r for r in d['results']}
        vals=[look[r['trial'],r['pattern'],r['elements_per_rank'],'nccl']['dynamic_median_us']/r['dynamic_median_us'] for r in d['results'] if r['method']=='topology']
        ratio=math.exp(st.mean(map(math.log,vals)))
        lines.append(f'| {n} | Topology / NCCL benefit, default mapping, {label} | {ratio:.3f}x |')
        summary.append(dict(n=n,run=label,geomean_dynamic_nccl_over_topology=ratio))
lines+=['','Ratios above one favor the named proposed variant. Ablation conditions used the same randomized-order, five-seed design as the main sweep and four methods. The fresh-process repeats use the same default mappings and test seeds in a new process group; two jobs are insufficient for across-day confidence intervals.','']
performance = ['## Measured speed and throughput', '',
'These supporting experiments measure communication completion time. Pretrained Mixtral tokens/s is reported separately in ../mixtral/REPORT.md. Model prediction errors later in this report are supporting diagnostics, not performance gains.', '',
'- Placement: the selected three-rank mapping gave 1.997x NCCL communication speedup over the default; four-rank heuristic and exhaustive mappings gave 2.378x and 2.327x. These are geometric means across all tested patterns, payload sizes, and traffic seeds on this shared-machine run.',
'- Scheduling: topology staging was slower than NCCL in aggregate at every tested mapping after metadata, planning, and communication were included. It improved over uniform Birkhoff staging by 1.13–1.17x on three-rank mappings; four-rank results were mixed.', '',
'Example measured dynamic-call latency at 16 MiB per source, balanced traffic (median of five condition medians; lower is faster):', '',
'| Ranks | Placement | NCCL ms | Birkhoff ms | Topology ms |', '|---|---|---|---|---|']
for n in (3,4):
    for label in ('default','heuristic' if n==3 else 'exhaustive'):
        d=json.loads((OUT/f'evaluation-{n}-{label}.json').read_text())
        vals={method:st.median(r['dynamic_median_us'] for r in d['results'] if r['method']==method and r['pattern']=='balanced' and r['elements_per_rank']==4194304)/1000 for method in ('nccl','birkhoff','topology')}
        performance.append(f'| {n} | {label} | {vals["nccl"]:.3f} | {vals["birkhoff"]:.3f} | {vals["topology"]:.3f} |')
text = report.read_text()+'\n'.join(lines)
text = text.replace('## Scope and environment','\n'.join(performance)+'\n## Scope and environment',1)
report.write_text(text)
(OUT/'supplement-summary.json').write_text(json.dumps(dict(validation_errors=errors,repeats=summary),indent=2)+'\n')
print('Appended model validation, contention ablation, and fresh-process repeat results.')
