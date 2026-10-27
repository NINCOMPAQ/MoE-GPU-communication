"""Audit completed follow-ups and produce compact, publishable evidence."""
import csv,hashlib,json,math,statistics as st,subprocess
from pathlib import Path
OUT=Path('experiments/results/followup')
expected={'full-adaptive':36,'full-adaptive-batches':108,'full-ablation':162,**{f'full-placement-{i}':9 for i in range(4)}}
data={}
for name,count in expected.items():
    d=json.loads((OUT/f'{name}.json').read_text())
    assert d['status']=='complete' and d['trained'] and len(d['results'])==count
    assert all(r['verified'] for r in d['results'])
    assert all(v>0 and math.isfinite(v) for r in d['results'] for v in r['samples_ms'])
    data[name]=d
replay=json.loads((OUT/'replay-three.json').read_text());assert replay['status']=='complete' and len(replay['results'])==2592 and all(r['verified'] for r in replay['results'])
checks=[json.loads((OUT/f'transport-check-{n}.json').read_text()) for n in (3,4)]
assert all(d['passed'] and d['checks']==301 for d in checks)
subprocess.run(['bin/python','experiments/followup/analyze.py'],check=True)
ratios=[]
for name,d in data.items():
    rows=[r for r in d['results'] if r['cache_state']=='repeated_input']
    lookup={(r['trial'],r['batch_per_rank'],r['sequence_length'],r['method']):r for r in rows}
    for method in sorted({r['method'] for r in rows}-{'nccl'}):
        vals=[r['tokens_s']/lookup[t,b,s,'nccl']['tokens_s'] for (t,b,s,m),r in lookup.items() if m==method]
        ratios.append(dict(run=name,method=method,reference='same-placement NCCL',geomean_speedup=st.geometric_mean(vals),wins=sum(v>1 for v in vals),matched_inputs=len(vals)))
placement=[]
for batch,length in [(1,128),(1,1024),(2,1024)]:
    a=[r['tokens_s'] for i in (0,3) for r in data[f'full-placement-{i}']['results'] if (r['batch_per_rank'],r['sequence_length'])==(batch,length)]
    b=[r['tokens_s'] for i in (1,2) for r in data[f'full-placement-{i}']['results'] if (r['batch_per_rank'],r['sequence_length'])==(batch,length)]
    placement.append(dict(batch_per_rank=batch,sequence_length=length,default_median_tokens_s=st.median(a),selected_median_tokens_s=st.median(b),median_throughput_gain_percent=100*(st.median(b)/st.median(a)-1),conditions_per_placement=len(a)))
for name,rows in [('scheduler-comparison',ratios),('placement-comparison',placement)]:
    with (OUT/f'{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
# Original 2.2 MB replay JSON remains local; retain every timing sample in compact CSV.
with (OUT/'replay-samples.csv').open('w') as f:
    keys=['trial','case','scale','cache_state','method','samples_us']
    w=csv.DictWriter(f,fieldnames=keys,lineterminator="\n");w.writeheader()
    for r in replay['results']:
        samplekey=next(k for k in ('samples_us','times_us','samples') if k in r)
        w.writerow({**{k:r[k] for k in keys[:-1]},'samples_us':json.dumps(r[samplekey],separators=(',',':'))})
lines=['# Completed Mixtral follow-up experiments','',
'All planned follow-up jobs completed. This supplements the original study; original baseline datasets are unchanged.','',
'## Findings','',
'Topology-aware GPU placement improves NCCL throughput in the alternating A–B–B–A process order. A is [2,3,4,5]; B is [4,7,6,5]. Both run identical NCCL code and three real-text input trials per shape per process.','',
'| Batch/GPU | Tokens/sequence | Default tokens/s | Selected tokens/s | Gain |','|---|---|---|---|---|']
for r in placement:lines.append(f"| {r['batch_per_rank']} | {r['sequence_length']} | {r['default_median_tokens_s']:.1f} | {r['selected_median_tokens_s']:.1f} | {r['median_throughput_gain_percent']:.1f}% |")
lines+=['','Custom scheduling does not beat same-placement NCCL overall. Larger actual batches reach 2,048 prompt tokens/GPU (batch 2 × 1,024 and batch 4 × 512). The contiguous routing-metadata gather is effectively tied with NCCL. Removing global fences and caching plans improve custom implementations relative to their own slower versions, without establishing a win over NCCL.','',
'| Run | Candidate | Geometric mean speedup vs NCCL | Matched inputs |','|---|---|---|---|']
for r in ratios:lines.append(f"| {r['run']} | {r['method']} | {r['geomean_speedup']:.4f}× | {r['matched_inputs']} |")
lines+=['','## Coverage and correctness','',
'- 342 completed full pretrained Mixtral timing conditions: 36 adaptive small-prefill, 108 adaptive batch-sweep, 162 balanced-placement scheduler ablations, and 36 ABBA placement conditions. Cold-cache diagnostic calls are included in these counts; they are separated from repeated-input comparisons.',
'- 2,592 communication-only conditions using recorded pretrained routes, with three grouped ranks and controlled traffic-volume scaling. These are not full-model throughput measurements.',
'- 602 exact integer transport checks across three/four ranks, covering all seven transport modes and recorded, zero, hotspot, and sparse demand.',
'- Every full-model condition passed output comparison with its same-placement NCCL reference. The balanced four-GPU jobs additionally reran independent HF checks at layers 0, 15, and 31. Adaptive jobs explicitly skipped fresh independent HF checks and retained the original validated checkpoint/implementation plus current NCCL output checks.','',
'## Adaptive placement under contention','',
'Adaptive jobs used GPUs [2,5,6,7]. Rank 0 owns one expert/layer; the other ranks rotate three/two/two expert ownership across layers. All eight pretrained experts remain resident and active, with the original top-2 router, FP16 weights, and no token dropping or quantization. This is a static capacity-aware placement selected at job admission, not live expert migration. Candidates and the NCCL reference use identical ownership. Admission and per-input hardware snapshots are retained; timing charges normal model/communication work.','',
'An earlier shared balanced-placement attempt produced partial data and did not finish. Those records remain local as failure diagnostics and are excluded from every completed count and comparison.','',
'## Reproduction and limits','',
'Run `bin/python experiments/followup/finalize.py` to audit saved complete datasets and regenerate reports. Use `run.py` for GPU experiments; it reuses completed checkpoints. See [instructions](../../followup/README.md), [detailed ablations](REPORT.md), [full-model samples](full-model-summary.csv), [scheduler comparisons](scheduler-comparison.csv), and [placement comparisons](placement-comparison.csv). Small complete full-model JSON files include individual timing samples, verification metrics, checkpoint identity, and contention snapshots. Larger original replay inputs remain on the DGX; `replay-samples.csv` retains all replay timing samples.','',
'ABBA reduces simple run-order confounding but is not independent-day replication or controlled interference. Within-job trials and three timed calls do not establish statistical significance for tiny effects. Adaptive placement experiments measure an implementation that fits shared capacity, not a comparison against a balanced placement that cannot fit that same capacity. All scheduler ratios hold ownership/mapping fixed. NVLink hardware utilization is not inferred from payload throughput. The [integrated paper](../project-results.pdf) now incorporates these follow-up results; this document retains the detailed follow-up audit.','']
(OUT/'SUMMARY.md').write_text('\n'.join(lines))
manifest={str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OUT.glob('*.json')) if p.name!='COMPLETE.json'}
(OUT/'COMPLETE.json').write_text(json.dumps(dict(status='complete',full_pretrained_conditions=342,trained_route_replay_conditions=2592,exact_transport_checks=602,expected_runs=expected,files=manifest),indent=2)+'\n')
print('Follow-up audit passed: 342 pretrained, 2592 replay, 602 exact transport checks.')
