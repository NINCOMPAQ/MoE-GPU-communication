"""RL training overhead, held-out wins/regressions, and actual-model throughput."""
import csv,hashlib,json,math,statistics as st
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from policy import load_policy
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/results/rl';MIX=ROOT/'experiments/results/mixtral'
training=[];models=[]
for variant in ('history','static'):
    for seed in (11,23,47):
        agent,payload=load_policy(OUT/f'agent-{variant}-{seed}.pt')
        assert len(payload['training'])==2 and {r['placement'] for r in payload['training']}=={'best','default'}
        assert sum(r['steps'] for r in payload['training'])==4000
        models.append(dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in agent.parameters()),steps=4000,wall_seconds=sum(r['wall_seconds'] for r in payload['training'])))
        for placement in ('best','default'):
            d=json.load(open(OUT/f'training-{placement}-{variant}-{seed}.json'))
            assert len(d['records'])==2000
            for r in d['records']:training.append(dict(variant=variant,seed=seed,placement=placement,**r))
rows=[];summaries=[]
for placement in ('best','default'):
    d=json.load(open(OUT/f'evaluation-{placement}.json'));assert d['status']=='complete' and len(d['results'])==1800
    assert all(r['verified'] for r in d['results'])
    lookup={(r['case'],r['mode']):r for r in d['results']}
    for r in d['results']:
        base=st.median(lookup[r['case'],'nccl']['samples_us']);top=st.median(lookup[r['case'],'topology']['samples_us']);median=st.median(r['samples_us'])
        rows.append(dict(placement=placement,case=r['case'],input_trial=r['input_trial'],phase=r['inference_phase'],context=r['context'],mode=r['mode'],median_us=median,nccl_speedup=base/median,topology_speedup=top/median,decision_us=st.median(r['decision_us']),choices='|'.join(r['choices']),verified=True))
    for mode in sorted({r['mode'] for r in d['results']}):
        selected=[r for r in rows if r['placement']==placement and r['mode']==mode]
        all_choices=Counter(v for r in selected for v in r['choices'].split('|'))
        summaries.append(dict(placement=placement,mode=mode,cases=len(selected),median_us=st.median(r['median_us'] for r in selected),geomean_speedup_vs_nccl=math.exp(st.mean(math.log(r['nccl_speedup']) for r in selected)),geomean_speedup_vs_topology=math.exp(st.mean(math.log(r['topology_speedup']) for r in selected)),fraction_faster_than_nccl=sum(r['nccl_speedup']>1 for r in selected)/len(selected),fraction_slower_than_nccl_by_5pct=sum(r['nccl_speedup']<1/1.05 for r in selected)/len(selected),fraction_faster_than_topology=sum(r['topology_speedup']>1 for r in selected)/len(selected),fraction_slower_than_topology_by_5pct=sum(r['topology_speedup']<1/1.05 for r in selected)/len(selected),median_decision_us=st.median(r['decision_us'] for r in selected),selected_nccl_fraction=all_choices['nccl']/sum(all_choices.values())))
for name,values in [('training-summary',models),('replay-measurements',rows),('replay-summary',summaries)]:
    with (OUT/f'{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
full=json.load(open(MIX/'rl-integration.json'));assert full['status']=='complete' and len(full['results'])==36 and all(r['verified'] for r in full['results'])
full_summary=[]
for phase in ('prefill','decode'):
    for length in sorted({r.get('sequence_length',r.get('prompt_length')) for r in full['results'] if r['phase']==phase}):
        for method in ('nccl','rl_history','rl_static'):
            selected=[r for r in full['results'] if r['phase']==phase and r.get('sequence_length',r.get('prompt_length'))==length and r['method']==method]
            full_summary.append(dict(phase=phase,context=length,method=method,median_ms=st.median(st.median(r['samples_ms']) for r in selected),median_tokens_s=st.median(st.median(r['throughput_samples_tokens_s']) for r in selected),input_trials=len(selected)))
with (OUT/'full-model-summary.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(full_summary[0]));writer.writeheader();writer.writerows(full_summary)
fig,axes=plt.subplots(1,2,figsize=(12,4))
for ax,variant in zip(axes,('history','static')):
    for seed in (11,23,47):
        selected=[r for r in training if r['variant']==variant and r['seed']==seed]
        # Placements are trained sequentially; running medians smooth timing noise.
        values=np.array([r['latency_us'] for r in selected]);smooth=[np.median(values[max(0,i-99):i+1]) for i in range(0,len(values),25)]
        ax.plot(range(0,len(values),25),smooth,label=f'seed {seed}')
    ax.axvline(2000,color='gray',ls='--');ax.set(title=f'{variant}: online measured training',xlabel='Training steps',ylabel='Rolling median measured latency (us)');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'training.png',dpi=180);fig.savefig(OUT/'training.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
for ax,placement in zip(axes,('best','default')):
    chosen=[r for r in summaries if r['placement']==placement and r['mode'].startswith('rl_')]
    ax.bar(range(len(chosen)),[r['geomean_speedup_vs_nccl'] for r in chosen]);ax.axhline(1,color='black');ax.set(xticks=range(len(chosen)),xticklabels=[r['mode'].removeprefix('rl_') for r in chosen],ylabel='NCCL time / policy time',title=f'Held-out actual-route replay: {placement}');ax.tick_params(axis='x',rotation=35)
fig.tight_layout();fig.savefig(OUT/'heldout-speedup.png',dpi=180);fig.savefig(OUT/'heldout-speedup.pdf');plt.close(fig)
lines=['# Optional RL scheduling extension: measured results','',
'## What was trained','',
'Only a small scheduling policy was trained; the Mixtral checkpoint was never trained or changed. This is one-step contextual actor-critic (a contextual bandit, gamma=0) with actual GPU communication latency rewards, not a simulator or a long-horizon placement agent. The actor selects among three valid backends: NCCL All-to-All(v), Birkhoff staging, and topology-aware staging. Choosing NCCL is allowed; a policy that learns to choose it does not establish a new communication algorithm.','',
'State has 39 features: normalized 4x4 traffic, fitted directed transfer costs, three recent per-action completion EWMAs, total-volume scale, row/column skew, and density. The history ablation zeros the three state-history features and omits their collective feedback overhead at inference. The 39-to-32 tanh actor/critic has 1,412 parameters. A categorical policy with measured reward -log(latency_us), Adam learning rate 0.002, critic baseline, entropy weight 0.02, and gradient clipping trains online.','',
'Three random seeds (11,23,47) and history/static variants each run 2,000 training steps on each of two GPU placements: 4,000 steps per agent and 24,000 actual measured training actions in total. Training includes real NCCL transfers. Reward includes metadata collection, inference/control coordination, planning, communication, and required recent-state feedback. Optimizer updates are outside individual reward timing; the total training wall-clock overhead below includes updates, buffer setup, synchronization, and sampled validation.','',
'## Data separation','',
'Routing matrices come from actual complete pretrained Mixtral forwards on WikiText text, including prefill and cached greedy decoding. Input trials 10,11,12 train; disjoint trials 20,21,22 test. These are also disjoint from core trials 0–4. Capture saves 4,224 actual dispatch/combine matrices: 2,112 train and 2,112 test. Communication replay uses FP16 sentinel payloads of exactly the recorded sizes; it does not replay expert computation. This preserves actual learned routing and transfer volume while allowing direct reward measurements. The separate full-model deployment below does execute the trained experts.','',
'Frozen policies are evaluated only after both training placements complete. Each placement samples 200 held-out matrices stratified over three unseen input trials. The same matrices are tested against NCCL, Birkhoff, topology, and all six frozen agents, with randomized method order and three timed calls per condition. Every held-out condition is payload verified. The final reporting max-rank reduction is outside timing; policy-required state feedback is inside timing. The per-rank traffic metadata gather is charged to every backend.','',
'## Training cost','',
'| Variant | Seed | Steps | Total wall seconds |','|---|---|---|---|']
for r in models:lines.append(f'| {r["variant"]} | {r["seed"]} | {r["steps"]} | {r["wall_seconds"]:.1f} |')
lines+=['','![Measured training](training.png)','','## Held-out communication performance','',
'Benefits are geometric means of matched-matrix baseline time / policy time. Above one means faster. The regression column counts cases at least 5% slower than the stated baseline, using median timing. These are descriptive results across three held-out input sequences, not independent-day significance claims.','',
'| Placement | Mode | Benefit vs NCCL | Benefit vs topology | Regress >5% vs NCCL | Regress >5% vs topology | NCCL action fraction | Decision us |','|---|---|---|---|---|---|---|---|']
for r in summaries:
    lines.append(f'| {r["placement"]} | {r["mode"]} | {r["geomean_speedup_vs_nccl"]:.3f}x | {r["geomean_speedup_vs_topology"]:.3f}x | {100*r["fraction_slower_than_nccl_by_5pct"]:.1f}% | {100*r["fraction_slower_than_topology_by_5pct"]:.1f}% | {100*r["selected_nccl_fraction"]:.1f}% | {r["median_decision_us"]:.1f} |')
lines+=['','![Held-out speed](heldout-speedup.png)','','## Actual pretrained-model policy deployment','',
'Seed 11 was fixed in design.json before training, not selected from test performance. Both history and static policies execute in actual four-GPU pretrained Mixtral inference on held-out input trials 20–22 and mapping [4,7,6,5]. Full-model latency includes policy feature construction, CPU inference, action broadcast, state feedback when required, and chosen communication. Output/logit and greedy continuation checks use matched NCCL execution. This has 36 verified timing conditions: 27 prefill and nine cached decode sequences. Prompt processing and generated-token rates are distinct.','',
'| Phase | Prompt tokens/GPU | Method | Latency ms | Aggregate tokens/s |','|---|---|---|---|---|']
for r in full_summary:lines.append(f'| {r["phase"]} | {r["context"]} | {r["method"]} | {r["median_ms"]:.2f} | {r["median_tokens_s"]:.1f} |')
lines+=['','## Interpretation and limits','',
'The policy may improve over the topology heuristic simply by selecting NCCL. Judge additional value against fixed NCCL and the static-state ablation after control overhead, not just against a slower staged backend. Reported action fractions expose this. Training loss alone is not a performance result. Even a policy that always chooses the fastest backend pays decision/coordination overhead; any measured regression is retained.','',
'Both training and evaluation use a shared DGX-1 with no dedicated fabric reservation. Unseen inputs are held out, but placements are both present in training. The experiment does not test unseen hardware or generalize to other models. The action space does not include arbitrary schedules, relays, or expert migration. Captured per-layer matrices are correlated within input sequences. There is no claim that recent-state information has independent predictive value unless the measured history variant beats the static ablation on held-out tests.','',
'Artifacts: agent-*.pt (CPU policy/optimizer checkpoints), training-*.json, trained-traces.json, evaluation-*.json, design.json, CSV tables and figures. Actual pretrained full-model policy samples and checks are in ../mixtral/rl-integration.json. The interrupted initial capture log is retained separately; the used capture was rerun cleanly and has capture-complete.json.','',
'Policy-gradient implementation reference: [PyTorch categorical REINFORCE](https://docs.pytorch.org/docs/stable/distributions.html#score-function).','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
(OUT/'source-sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'experiments/rl').glob('*.py')},indent=2)+'\n')
print(f'RL analysis complete: {len(training)} measured training actions, {len(rows)} verified held-out replay conditions, {len(full["results"])} actual-model timing conditions.')
